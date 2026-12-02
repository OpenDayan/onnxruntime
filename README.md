# Dayan ONNX Runtime Plugin EP

本项目提供独立的 `DayanExecutionProvider`,不修改官方 ONNX Runtime。

当前支持标准 ONNX 算子:

```text
MatMul, Add, Mul, Sub, Div, Sigmoid, Conv, MaxPool,
Concat, Split, Slice, Resize, Transpose, Softmax, ReduceMax, TopK,
ArgMax, NonMaxSuppression, GatherND
```

设备内核来自 dayan-base 仓库的 `demo/onnx/kernel_*.cpp`，经 dycc 编译后链接进 EP。

## 1. 目录结构

```text
src/                  EP 插件、算子实现与设备 runtime
scripts/              SDK 下载、内核编译、仿真器启动、回归入口
tools/                YOLO 图片预处理与检测结果可视化
docs/                 添加算子等说明文档
tests/
  unit/               主机侧单元测试(不需要设备)
  direct/             直调设备内核的算子数值测试
  integration/        ONNX Runtime/EP 集成测试(CPU/NPU 对比)
  models/             测试模型与输入数据生成脚本
  operators/          每个算子的 prepare.sh/run.sh 测试入口
  assets/             YOLOv8n 测试图片
```

## 2. 环境要求

| 仓库 | 分支 | 用途 |
|---|---|---|
| onnxruntime(本仓库) | `main` | EP 插件、runtime、测试 |
| dayan-base | `rvtv2/stable` | 当前 ONNX 内核源码(demo/onnx)、dycc 编译器、dayan_server、设备固件 |
| npu-cluster-sim | `main` |  RTL 模拟  |
| dayan-emu | `rvtv2/stable` | C 模拟  |

配置环境变量：

```bash
export DAYAN_ROOT=/path/to/dayan-base
export RTLSIM_ROOT=/path/to/npu-cluster-sim
export DAYAN_EMU_DIR=/path/to/dayan-emu
```

## 3. 首次准备与编译

首次使用前:

1. 安装 Python 依赖:

```bash
pip install -r requirements.txt
```

YOLOv8n 原图测试还需要 `pkg-config` 能找到 `gdk-pixbuf-2.0` 开发文件（如 Ubuntu 的 `libgdk-pixbuf-2.0-dev`），用于在 C++ 测试进程内读图。

2. 构建需要网络:首次运行会下载官方 ONNX Runtime 1.26.0 SDK(带 sha256
校验);首次跑 YOLOv8n 测试时 ultralytics 会自动下载 `yolov8n.pt` 权重,
并导出为固定参数的 ONNX 模型(版本锁定 ultralytics==8.4.92)。

一键构建（准备 SDK、编译 Dayan-base 的设备算子及 `yolov8n_fp16` 整网内核、构建 ONNX 插件和运行单元测试）：

```bash
./scripts/configure_build.sh
```

也可以分步执行:

```bash
./scripts/fetch_onnxruntime_sdk.sh    # 下载/校验 ONNX Runtime SDK
export DAYAN_KERNEL_OBJECT_DIR="$PWD/build/dayan-migration/kernels"
./scripts/build_dayan_kernels.sh      # dycc 编译设备内核

cmake -S . -B build/dayan-migration \
  -DDAYAN_ROOT="${DAYAN_ROOT}" \
  -DDAYAN_KERNEL_OBJECT_DIR="${DAYAN_KERNEL_OBJECT_DIR}" \
  -DONNXRUNTIME_ROOT="$PWD/build/ort-sdk" \
  -DONNXRUNTIME_LIB_DIR="$PWD/build/ort-sdk/lib" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/dayan-migration --parallel 8
```

## 4. 启动和检查设备

已有服务直接使用它的 socket。新开 RTL 时先设置 `RTLSIM_ROOT` 和 `DAYAN_ROOT`：

```bash
export DAYAN_TC_SESSION="yolov8n-rtl-$$"
export DAYAN_SERVER_SOCKET="/tmp/${DAYAN_TC_SESSION}.sock"
bash scripts/start_rtl_sim.sh
```

看到 `READY` 就可以连接；脚本已在 tmux 中发送 `c`，无需手动输入。

启动 `dayan-emu`（先设置 `DAYAN_EMU_DIR`）：

```bash
make -C "$DAYAN_EMU_DIR" qemu NPU_QEMU_JOBS=8
make -C "$DAYAN_EMU_DIR" -j4 NPU_QEMU_JOBS=8
bash scripts/start_emu_sim.sh
```

RTL 或 FPGA 设备服务就绪后，检查 `DAYAN_SERVER_SOCKET` 是否指向该服务：

```bash
test -S "$DAYAN_SERVER_SOCKET"
```

这个命令只检查 socket 文件；实际推理用第 6 节单图命令确认。不另建设备直跑程序。

## 5. 测试

```bash
bash scripts/run_dayan_tests.sh                 # 全部(direct+EP 各一遍)
bash scripts/run_dayan_tests.sh <op> [<op> ...] # 只跑指定算子
```

## 6. YOLOv8n FP16 单启动测试

从本仓库根目录执行。先设置 `DAYAN_ROOT`，完成构建并启动设备服务。

- **Host 测试**：`tests/integration/test_dayan_yolov8n.cpp` 读原图、缩放补边、生成 FP16 RGB，并通过 `Ort::Session::Run` 发起推理。
- **Dayan EP**：`src/runtime/yolov8n_fp16.cpp` 把 ONNX 的 RGB 张量排成设备的 C16 布局，负责上传、启动和回读。
- **Device**：Dayan-base 的 `yolov8n_fp16` 是唯一的整网内核入口。卷积、池化、解码和 NMS 都在这一次提交里执行。

### 6.1 首次准备模型和权重

```bash
bash tests/operators/yolov8n/prepare.sh
```

这一步**不读图片**。它生成 FP16 输入的 ONNX 模型，以及 NPU 运行时直接加载的权重、偏置和解码常量（`build/yolov8n/weights-fp16/`）。同一个模型的所有图片共用这套文件。权重打包使用本仓库的 `tools/pack_yolov8n_fp16_weights.py`，读取配套 Dayan-base 的 `yolov8n_graph.h` 获取设备权重布局，不维护第二份布局表。

### 接到 RTL 模拟器

在 ONNX 仓库按第 4 节运行 `bash scripts/start_rtl_sim.sh`。看到 `READY` 后，另一个终端也从 ONNX 仓库根目录运行：

```bash
export DAYAN_SERVER_SOCKET=/tmp/yolov8n-rtl-12345.sock  # 换成启动终端里的同一个 socket 路径
export DAYAN_YOLOV8N_TIMEOUT_MS=3600000              # RTL 等待上限 1 小时，不影响设备周期
bash tests/operators/yolov8n/run.sh
```

首次需要先构建并执行 §6.1。模拟器已经启动时，直接用它的 socket，不用再启动一次。多图只需在 `run.sh` 加 `--image-dir DIR --yolov8n-pipeline-depth 3`。

### 6.2 从原图测延迟和流水吞吐

```bash
# 默认 bus.jpg；也可传 --image /path/to/photo.jpg
bash tests/operators/yolov8n/run.sh

# 整个目录：每张图一次，最多 4 帧并发
bash tests/operators/yolov8n/run.sh --image-dir /path/to/images --yolov8n-pipeline-depth 4
```

```text
Host   读图 → 解码 → 缩放补边 → 直接转 FP16 RGB → 打包 C16 → 上传                     回读框
Device                                                        整网推理 → 筛选、排序、NMS
```

计时从每帧读原图开始，不再提前生成图片张量或写中间文件。ORT 输入是 `[1,640,640,3]` FP16 RGB，EP 打包成 NPU 使用的 `640×640×16` FP16 布局。**C16 是每像素留 16 个通道槽，不是另一种精度**。回读的是最终 `[K,6]` 检测框（在 ORT API 中零补齐为 `[1,300,6]`），不是 8,400 条原始预测。框位置和分数用 FP32 表示，不是图片输入中间格式。目录模式尽可能让不同帧的 Host 预处理和设备执行重叠；深度 `1` 是串行基线。

| 参数 | 作用 |
| --- | --- |
| `--image FILE` | 单张原图，默认 `bus.jpg`。也可用 `DAYAN_YOLO_IMAGE` 设置默认图。 |
| `--image-dir DIR` | 扫描目录顶层的 JPEG、PNG、BMP，每图一次，不额外预热。 |
| `--frames N` | 重复处理单张原图 `N` 帧，`N>1` 时额外预热一帧，不计入 FPS。 |
| `--yolov8n-pipeline-depth N` | 同时在途的帧数，支持 `1`–`8`，默认 `1`。 |
| `--verify` | 吞吐计时结束后才跑 CPU 参考，并检查每张图；默认关。 |
| `--verify-iou N` | 可选，配合 `--verify` 设置输出框匹配的 IoU 下限，默认 `0.95`。 |
| `--pipeline-check` | 单图专用：额外检查原图和翻转图的设备并发结果，要求深度大于 `1`。 |
| `DAYAN_YOLOV8N_FP16_DEBUG=1` | 打印设备周期和 FP16 runner 墙钟。正式压测时关闭。 |

`preprocess_mean_ms` 是每帧读图、解码、缩放和转 FP16 的平均时间，不等于墙钟上的额外耗时。`batch_wall_ms` / `fps` 包含这些步骤和FP16/C16 打包、上传、NPU（含 NMS）和下载，不含额外的 CPU 参考对比或绘图。首张图的检测结果保存在 `build/yolov8n/batch-results/`（单图在 `build/yolov8n/images/<图片名>/results/`）。本入口只支持 FP16。将来支持 INT8 时会使用独立的 `yolov8n_int8` 内核，还需要相应的量化模型和量化参数，不能只切换输入类型。
