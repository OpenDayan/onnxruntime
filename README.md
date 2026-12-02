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

2. 构建需要网络:首次运行会下载官方 ONNX Runtime 1.26.0 SDK(带 sha256
校验);首次跑 YOLOv8n 测试时 ultralytics 会自动下载 `yolov8n.pt` 权重,
并导出为固定参数的 ONNX 模型(版本锁定 ultralytics==8.4.92)。

一键构建(SDK 准备 + dycc 编译 dayan-base 的 `demo/onnx/kernel_*.cpp`
+ cmake + 单元测试):

```bash
./scripts/configure_build.sh
```

也可以分步执行:

```bash
./scripts/fetch_onnxruntime_sdk.sh    # 下载/校验 ONNX Runtime SDK
./scripts/build_dayan_kernels.sh      # dycc 编译设备内核

mkdir -p build/dayan
cd build/dayan
cmake ../.. \
  -DDAYAN_ROOT="${DAYAN_ROOT}" \
  -DONNXRUNTIME_ROOT=$PWD/../../build/ort-sdk \
  -DONNXRUNTIME_LIB_DIR=$PWD/../../build/ort-sdk/lib \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
make -j8
```

## 4. 启动和检查设备

已有服务直接使用它的 socket。新开 RTL 时先设置 `RTLSIM_ROOT` 和 `DAYAN_ROOT`：

```bash
export DAYAN_TC_SESSION="yolov8n-rtl-$$"
export DAYAN_SERVER_SOCKET="/tmp/${DAYAN_TC_SESSION}.sock"
bash scripts/start_rtl_sim.sh
```

启动 `dayan-emu`（先设置 `DAYAN_EMU_DIR`）：

```bash
make -C "$DAYAN_EMU_DIR" qemu NPU_QEMU_JOBS=8
make -C "$DAYAN_EMU_DIR" -j4 NPU_QEMU_JOBS=8
bash scripts/start_emu_sim.sh
```

RTL 或 FPGA 的在线检查（先按 Dayan 的 `demo/networks/yolov8n/README.md` 构建工具）：

```bash
export DAYAN_SERVER_SOCKET="${DAYAN_SERVER_SOCKET:-/tmp/dayan-server.sock}"
timeout 10s "$DAYAN_ROOT/build/yolov8n/yolov8n" --check-device
```

退出码 `0` 且输出 `Dayan online` 表示拓扑查询成功。RTL 和 FPGA 已实测在线；整网只在 FPGA Tiny 单核（768 KiB URAM）验证。查询不启动内核。

## 5. 测试

```bash
bash scripts/run_dayan_tests.sh                 # 全部(direct+EP 各一遍)
bash scripts/run_dayan_tests.sh <op> [<op> ...] # 只跑指定算子
```

## 6. YOLOv8n FP16 单启动测试

使用包含配套 YOLOv8n 源码的 `dayan-base:rvtv2/stable`，完成第 3、4 节。

```bash
bash tests/operators/yolov8n/prepare.sh
MODEL="$PWD/build/yolov8n/yolov8n_manual.onnx"
DATA="$PWD/build/yolov8n/images/bus/data"
FIXTURE="$PWD/build/yolov8n/fp16-fixture"
python3 "$DAYAN_ROOT/demo/networks/yolov8n/pack_yolov8n_fixture.py" \
  --model "$MODEL" --out "$FIXTURE"
```

只接受匹配的 manual ONNX。若指纹不符，换配套模型；打包与测试用同一个 `MODEL`。改过 `DAYAN_YOLO_IMAGE` 时，同步修改 `DATA`。

```bash
BUILD_DIR="${BUILD_DIR:-$PWD/build/dayan-migration}"
for mode in fused seq; do
  DAYAN_YOLOV8N_FP16_CYCLES=1 "$BUILD_DIR/test_dayan_yolov8n" --smoke \
    --model "$MODEL" --plugin "$BUILD_DIR/libdayan_ep.so" \
    --kernel-elf "${DAYAN_KERNEL_ELF:-dummy}" --data-dir "$DATA" \
    --yolov8n-fp16-dir "$FIXTURE" --yolov8n-mode "$mode"
done
```

检查 `launches=1`。去掉 `--smoke` 才跑严格 FP32 检测对比；只查分区用 `--assignment-only`。

旧路径：不设 `YOLO_FP16_DIR`，运行 `bash scripts/run_dayan_tests.sh yolov8n` 或 `bash scripts/run_dayan_tests.sh yolov8n-official`。

### 可选：同一 Session 的 FP16 多帧流水

使用配套 `dayan-base` 并重建 EP。添加 Dayan EP option
`yolov8n_fp16_pipeline_depth=4`（默认 `1`；`fused` 支持 `1`–`8`，`seq` 只支持 `1`）。
在**同一个** `Ort::Session` 上并发调用 `Run`，每次使用独立的输入和输出；连续同步调用不会产生帧间重叠。
每次仍输入一张 FP32 `[1,3,640,640]`，每张仍只启动一次，输出和 ONNX 后处理不变。
槽深决定在途帧和内存上限；先用 `4`，再按吞吐和延迟需求测试 `8`。

复用上面的板测命令（`--yolov8n-mode fused`），追加
`--yolov8n-pipeline-depth 4 --pipeline-check`。该测试在同一 Session 上并发提交原图和水平翻转图，
检查所有返回的检测框与逐张串行参考完全一致。
