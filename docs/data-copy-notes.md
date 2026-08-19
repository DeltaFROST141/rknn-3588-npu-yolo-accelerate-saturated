# 数据拷贝与传输操作全景笔记

> 归纳本项目（RK3588 YOLOv5 实时检测流水线）中所有的数据拷贝与数据传输操作。
> 按数据流顺序逐一列出：每一项标明位置、搬运方式、数据量、发生频率，以及它为什么这样设计。

## 总览：一帧数据的完整旅程

```
磁盘 .h264 文件
   │  (B4) 一次性整读进内存, ~55MB
   ▼
std::vector<uint8_t> 码流缓冲
   │  (A1) 零拷贝: mpp_packet 直接指向缓冲区, 8KB 分片
   ▼
MPP 硬解码器 (VPU)
   │  (A2) DMA 写 NV12 帧 → MPP 内部 DRM buffer (上限 24 个, 循环复用)
   │  (A3) 回调只传指针 (virt_addr + fd), 不拷贝
   ▼
RGA 2D 引擎
   │  (A4) 硬件搬运: NV12(~1.38MB) → RGB888(1.17MB), 转格式 + resize 一步完成
   ▼
cv::Mat (堆内存, 每帧新分配)
   │  (A5)(A6) 入队出队均为浅拷贝: 只拷 Mat 头, refcount 加一, 像素不动
   ▼
worker 线程
   │  (A7) 全流水线唯一一次 CPU 逐字节拷贝:
   │       NEON XOR-128 把 1.17MB 写入 NPU 可见 DMA-BUF, ~0.4ms
   ▼
NPU (rknn_run)
   │  (A8) driver 自动 flush 输入 cache; NPU 经 DMA 直读输入、
   │       直写 3 个输出张量 (int8, 共 ~2.14MB) 到输出 DMA-BUF; 自动 invalidate cache
   ▼
后处理 (CPU)
   │  (A9) 原地读 DMA-BUF, NEON fast-skip, 不拷输出张量
   ▼
检测结果 vector<Detection>
   │  (A10) std::move 进 results map, 主线程再 std::move 取走, 零元素拷贝
   ▼
主线程 FPS 统计
```

结论先行：**每帧稳态路径上，CPU 逐字节搬运只有一次（A7 的 1.17MB XOR 拷贝）**，其余搬运全部交给 VPU、RGA、NPU 的 DMA 完成，或者用指针（refcount、move）代替。

---

## A. 每帧热路径上的拷贝与传输

### A1. 码流喂给 MPP：零拷贝指针引用

- 位置：`src/decoder/mpp_decoder.cpp` 的 `Decode()`（`mpp_packet_set_data` 等，约 139 到 145 行）
- 方式：`mpp_packet_set_data(packet, pkt_data)` 与 `mpp_packet_set_pos` 让 MppPacket 直接指向调用方的码流缓冲区，`decode_put_packet` 之后由 VPU 读取。**没有 memcpy**。
- 数据量：每次 8KB 分片（`main.cpp` 中 `CHUNK = 8192`），指针传递本身零成本。
- 前提约束：调用方缓冲区（`read_stream` 里的 `bs` vector）在整个解码期间必须存活，本项目满足（整文件常驻内存）。

### A2. VPU 硬解写出 NV12：DMA 写入 DRM buffer 组

- 位置：`src/decoder/mpp_decoder.cpp` info_change 分支（约 198 到 226 行）
- 方式：`mpp_buffer_group_get_internal(&frm_grp, MPP_BUFFER_TYPE_DRM)` 建组，`mpp_buffer_group_limit_config(frm_grp, buf_size, 24)` 限 24 个 buffer。解码器硬件把每帧 NV12 **DMA 写入**这些 DRM buffer，CPU 全程不碰像素。
- 数据量：720p NV12 每帧约 1.38MB（1280×720×1.5，实际按 stride 对齐略大）。

### A3. 解码回调取帧：只传指针，不传数据

- 位置：`src/decoder/mpp_decoder.cpp`（约 251 到 256 行）
- 方式：`mpp_buffer_get_ptr` 取虚拟地址、`mpp_buffer_get_fd` 取 DMA-BUF fd，连同宽高 stride 一起传给回调 `on_mpp_frame`。
- 关键约束：**回调返回后这块 NV12 buffer 会被解码器循环复用**（组内只有 24 个），所以数据必须在回调内离开这块内存，这就是 A4 存在的原因（见 `main.cpp` 69 到 70 行注释）。

### A4. RGA 单步转换：每帧第一次真正的数据搬运（硬件完成）

- 位置：`src/preprocess/rga_nv12_to_rgb.cpp` 的 `nv12_to_rgb_mat_rga()`
- 方式：
  1. `rgb_out.create(640, 640, CV_8UC3)` 每帧在堆上新分配一块独立 RGB 缓冲（1.17MB）；
  2. `wrapbuffer_virtualaddr` 把源（MPP 的 NV12 虚拟地址，带 stride）和目的（cv::Mat 的 data）都包装成 RGA buffer 描述，包装本身不拷数据；
  3. `imresize(src, dst)` 由 **RGA 2D 引擎一步完成 NV12 到 RGB888 的格式转换加 resize**，读约 1.38MB、写 1.17MB，不占 CPU。
- 为什么必须搬：见 A3，NV12 源 buffer 马上要被复用；同时顺路完成了模型要求的 640×640 缩放，一次搬运干了三件事（搬出、转格式、缩放）。
- 这是 README 中“MPP 硬解 + 单步 RGA”优化点，收益 100 到 163 FPS。

### A5. 帧入队：cv::Mat 浅拷贝（refcount）

- 位置：`src/main.cpp` 的 `on_mpp_frame()`（85 到 89 行）与 `src/inference/worker_pool.cpp` 的 `SubmitFrame()`（78 到 93 行）
- 方式：`item.rgb_640 = rgb` 只是 cv::Mat 头拷贝加引用计数加一；`tasks.push({id, frame})` 拷贝的是 `FrameItem` 结构（一个 Mat 头加两个 int），**像素数据不动**。cv::Mat 的 refcount 是原子操作，跨线程传递安全。
- 背压机制：队列长度上限 10，满则生产者每 1ms 轮询退避，防止解码太快撑爆内存。

### A6. worker 出队：同样是浅拷贝

- 位置：`src/inference/worker_pool.cpp` 的 `Worker()`（55 到 56 行）
- 方式：`task = tasks.front(); tasks.pop();` 在 mutex 保护下完成，拷的还是 Mat 头。此后该帧像素的所有权实际转移到 worker（队列中的副本随 pop 析构，refcount 减一）。

### A7. 写入 NPU 输入：全流水线唯一一次 CPU 逐字节拷贝

- 位置：`src/inference/yolov5_detector.cpp` 的 `copy_uint8_to_int8_shift128()`（21 到 43 行），在 `Run()` 第 150 行调用
- 方式：把 cv::Mat 堆内存中的 1.17MB RGB888（640×640×3）拷入 `input_mem_->virt_addr`（NPU 可见 DMA-BUF），**拷贝同时融合 uint8 到 int8 的转换**：逐字节 XOR 0x80，数学上等价于减 128。
- 实现细节：NEON `vld1q_u8` 加 `veorq_u8` 加 `vst1q_u8`，16 字节向量并行，主循环 64 字节展开让乱序流水把 LSU 喂满；尾部有 16 字节和逐字节兜底。非 ARM 平台退化为标量循环。
- 成本：约 0.4ms 每帧，内存带宽 bound（见文件内注释与 `[STAGE x50]` 打点）。
- 为什么存在：`pass_through=1` 要求喂给 NPU 的就是量化后的 int8 数据。yolov5s 量化参数（mean 0、std 255、zp 负 128、scale 约 255 分之 1）下，driver 的 normalize 加 quant 恰好等价于减 128，所以这次“反正躲不掉的拷贝”顺路把转换也做了，driver 端就完全不用做前置算子。

### A8. CPU 与 NPU 之间的传输：零拷贝 DMA-BUF 加自动 cache 同步

- 位置：`src/engine/rknn_engine.cpp` 的 `RunZeroCopy()`（148 到 156 行），buffer 绑定在 `LoadModelFile()`（95 到 129 行）
- 方式：
  - 初始化时 `rknn_create_mem` 分配输入 1 块、输出 3 块 DMA-BUF，`rknn_set_io_mem` **一次性绑定**到 context；
  - 之后每帧只调 `rknn_run(ctx, nullptr)`。driver 默认自动 flush 输入 cache（TO_DEVICE 方向）、invalidate 输出 cache（FROM_DEVICE 方向），不需要手动 `rknn_mem_sync`（只有打开 `RKNN_FLAG_DISABLE_FLUSH_*` 才要手动）；
  - NPU 经 DMA 直读输入 buffer（1.17MB），直写 3 个输出张量（int8 NCHW：255×80×80 加 255×40×40 加 255×20×20，合计约 2.14MB）。
- 消除了什么：传统路径 `rknn_inputs_set` 会在 API 内部把输入再 memcpy 一次并做 normalize quant，`rknn_outputs_get` 会把输出拷出来（要 float 还得转换）。零拷贝路径把这两处 API 内部拷贝都消除了。README 中此项收益 163 到 175 FPS。

### A9. 后处理：原地读输出张量，不拷贝

- 位置：`src/inference/yolov5_detector.cpp` 的 `Run()`（169 到 178 行）与 `src/postprocess/yolov5_nms.cpp`
- 方式：`post_process` 直接把 `output_tensors_[i].data`（即输出 DMA-BUF 的 virt_addr）当 `int8_t*` 读。NEON fast-skip 每次比较 16 个 grid 位置的置信度，约 99% 的位置直接跳过，只有命中才走标量 `handle_hit`。
- 残余小拷贝（数据量可忽略）：
  - 命中框的 `boxes` `objProbs` `classId` 三个 vector 的 `push_back`（每帧几十个 float 和 int）；
  - `strncpy(group->results[i].name, label, OBJ_NAME_MAX_SIZE)` 拷类名字符串；
  - `memset(group, 0, sizeof(detect_result_group_t))` 清零结果结构。

### A10. 结果回传：move 语义，零元素拷贝

- 位置：`src/inference/worker_pool.cpp`（71 行与 103 行）
- 方式：
  - worker 端 `results.insert({task.first, std::move(detections)})`：vector 整体**移动**进 map（只交换内部指针）；
  - 主线程 `GetResult` 里 `objects = std::move(it->second)` 再移动出来，随后 `erase`。
  - 两端用 `mtx2` 互斥保护，主线程按帧 id 轮询取（1ms 间隔，5s 超时）。
- 之前一步 `ConvertDetections`（`yolov5_detector.cpp` 46 到 62 行）把内部 `detect_result_group_t` 逐条翻译成 `Detection` push_back，属于小结构体值拷贝，每帧 8 到 16 条，可忽略。

---

## B. 初始化阶段的一次性拷贝

### B1. 模型文件加载：fread 整文件进堆

- 位置：`src/engine/rknn_helpers.h` 的 `load_model()`（22 到 46 行）
- 方式：`fopen` 加 `fseek` 测长，`malloc` 后一次 `fread` 整个 .rknn（约 8MB）。
- 注意点：**每个 worker 各自 LoadModel**（`worker_pool.cpp` 的 `Start()`），12 个 worker 就把模型文件读 12 次、`rknn_init` 12 次。文件读走 page cache 不慢，且这是 RKNN 多 context 多核并行的必要代价（每个 context 独立），属一次性成本。

### B2. rknn_init 内部拷贝

- `rknn_init(&ctx, model, model_len, 0, NULL)` 在 driver 与 runtime 内部解析并复制模型数据（网络权重最终进 NPU 可访问内存），对上层是黑盒，一次性。之后上层的 `model` 缓冲即可释放。

### B3. 零拷贝 I/O buffer 的建立

- 位置：`src/engine/rknn_engine.cpp`（95 到 129 行）
- `rknn_create_mem(ctx, size_with_stride)` 每个 context 分配输入 1 块加输出 3 块 DMA-BUF（物理连续、CPU 与 NPU 共享），`rknn_set_io_mem` 绑定。这是让 A7 与 A8 成为可能的一次性铺垫。析构时 `rknn_destroy_mem` 先于 `rknn_destroy` 释放（顺序敏感）。

### B4. 视频码流整读

- 位置：`src/main.cpp` 的 `read_stream()`（102 到 103 行）
- `std::vector<uint8_t> bs((std::istreambuf_iterator<char>(f)), ...)` 一次性把约 55MB 裸 H.264 读进内存。之后 A1 的零拷贝分片全部指向这块常驻缓冲。

### B5. tensor 元数据转换

- `rknn_tensor_attr_convert`（`rknn_helpers.h`）与 `nn_tensor_attr_to_cvimg_input_data`（`tensor_types.h`）把 attr 结构在两套类型间转录，几十字节，可忽略。

---

## C. 诊断工具 npu_only_bench 中的拷贝（src/bench/npu_throughput.cpp）

| 编号 | 操作 | 位置 | 频率 |
|---|---|---|---|
| C1 | `load_model_file` 一次 fread，**多个 ctx 共享同一份** model_data（对比主程序每 worker 读一次） | 37 到 48 行 | 一次 |
| C2 | 输入准备：`input_data.assign(bytes, 0)` 清零；可选 `imread` 加 `cvtColor` 加 `resize`（OpenCV 内部各有分配与拷贝）；标量 XOR 0x80 写入 | 143 到 165 行 | 一次 |
| C3 | `memcpy(input_mems[i]->virt_addr, input_data.data(), size)` 把准备好的输入灌进每个 ctx 的 DMA-BUF | 166 行 | 每 ctx 一次 |
| C4 | `shared_src = input_data`：vector 深拷贝约 1.17MB，作为 sim_memcpy 的共享只读源 | 199 行 | 一次 |
| C5 | 可选 sim_memcpy：每次 `rknn_run` 前重复一遍主流水线的 NEON XOR 拷贝（与 A7 同行为） | 54 到 77 行 | 每次推理（仅开关打开时） |

C5 的实验意义：验证“A7 的 DDR 带宽占用是否在拖累 NPU”。结论是只损失约 0.8 FPS，**DDR 争夺不是 175 对 180 FPS 缺口的元凶**（见文件头注释）。

---

## D. 部署层的数据传输（yolorun.sh，PC 到板子）

1. `adb push` 二进制（`yolov5_thread_pool`、`npu_only_bench`）、全部 `lib*.so`、模型 `.rknn`、视频 `.h264`、`bus.jpg`，经 USB 传到板上 `/userdata/yolo_phase1/`；
2. 模型（约 8MB）和视频（约 55MB）推送前先 `adb shell test -f` 检查板上是否已存在，**存在则跳过**，避免重复传大文件；
3. 运行时 stdout 经 `adb shell` 流回 PC，`grep --line-buffered -oE` 只提取 FPS、AvgDet、错误、STAGE 字段。

---

## E. 设计层面的归纳：消除了哪些拷贝、否决了哪些方案

**已消除的拷贝**

1. `rknn_inputs_set` 内部的输入 memcpy 加 normalize quant 前置算子 —— 用 `rknn_create_mem` 加 `rknn_set_io_mem` 加 `pass_through=1` 加 A7 的融合 XOR 拷贝替代（163 到 175 FPS）；
2. `rknn_outputs_get` 的输出拷贝（以及潜在的 int8 转 float）—— 输出 DMA-BUF 原地读，后处理直接吃 int8 配 `deqnt_affine_to_f32` 按需反量化；
3. MPP 包输入侧的码流拷贝 —— `mpp_packet_set_data` 指针引用；
4. 帧数据跨线程传递的像素拷贝 —— cv::Mat refcount 浅拷贝；
5. 结果跨线程传递的元素拷贝 —— 两端 `std::move`。

**试过但否决的方案**

- 把 postprocess 解耦到独立线程池：需要把约 2.2MB 的输出张量 heap copy 一份带走（因为 DMA-BUF 会被下一帧覆写），实测反而掉 12 FPS，弃用（见 `worker_pool.cpp` 41 行注释）。这从反面印证：**本架构下多一次 MB 级拷贝的代价高于它换来的并行收益**。

**每帧搬运量小结（稳态）**

| 执行者 | 读 | 写 | 说明 |
|---|---|---|---|
| VPU (MPP) | 码流分片 | ~1.38MB NV12 | DMA，A2 |
| RGA | ~1.38MB NV12 | 1.17MB RGB888 | 硬件转换加缩放，A4 |
| CPU (worker) | 1.17MB | 1.17MB | 唯一 CPU 逐字节拷贝，融合 XOR-128，约 0.4ms，A7 |
| NPU | 1.17MB 输入 | ~2.14MB 输出 | DMA 加自动 cache 同步，A8 |
| CPU (后处理) | ~2.14MB（NEON 扫描，99% 快速跳过） | 几 KB 结果 | 原地读，A9 |

剩下无法消除的 CPU 端开销（A7 拷贝加 A9 扫描加调度）约折合 5 FPS，即 175 对 180.5 的裸 NPU 上限差距，README 判定为本架构不可压缩开销。
