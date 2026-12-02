#!/usr/bin/env bash
#***************************************************************************************
# Copyright (c) 2026 Institute of Computing Technology, Chinese Academy of Sciences
#
# onnxruntime is licensed under the Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#     http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
#
# See the Mulan PSL v2 for more details.
#***************************************************************************************

# Shared artifact paths. run.sh sources this file without preparing the model.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON_EXECUTABLE:-python3}"
MODEL_DIR="${ROOT_DIR}/build/yolov8n"
MODEL="${MODEL_DIR}/yolov8n_fp16_input.onnx"
WEIGHTS_DIR="${MODEL_DIR}/weights-fp16"

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

set -euo pipefail

SOURCE_MODEL="${MODEL_DIR}/yolov8n_manual.onnx"
GRAPH_HEADER="${DAYAN_ROOT:?set DAYAN_ROOT to the dayan-base repository root}/demo/networks/yolov8n/yolov8n_graph.h"
[[ -r "${GRAPH_HEADER}" ]] || { echo "Missing Dayan YOLOv8n graph: ${GRAPH_HEADER}" >&2; exit 1; }

# The original export is only used to generate the verified model with manual post-processing.
EXPORT_MODEL="${MODEL_DIR}/yolov8n.onnx"
mkdir -p "${MODEL_DIR}"
if [[ ! -f "${EXPORT_MODEL}" ]]; then
  "${PYTHON}" "${ROOT_DIR}/tools/export_yolov8n.py" --output-dir "${MODEL_DIR}"
fi
"${PYTHON}" "${ROOT_DIR}/tests/models/make_yolov8n_manual.py" \
  --official "${EXPORT_MODEL}" --output "${SOURCE_MODEL}" --fp16-input-output "${MODEL}" \
  --fp16-reference-output "${MODEL_DIR}/yolov8n_fp16_reference.onnx"
"${PYTHON}" "${ROOT_DIR}/tools/pack_yolov8n_fp16_weights.py" \
  --model "${SOURCE_MODEL}" --graph-header "${GRAPH_HEADER}" --out "${WEIGHTS_DIR}"
