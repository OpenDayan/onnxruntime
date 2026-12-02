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

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/prepare.sh"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build/dayan-migration}"

image=""
image_dir=""
args=()
while (($#)); do
  case "$1" in
    --image|--image-dir|--frames|--verify-iou|--yolov8n-pipeline-depth)
      [[ $# -ge 2 ]] || { echo "Missing argument for $1" >&2; exit 2; }
      case "$1" in
        --image) image="$2" ;;
        --image-dir) image_dir="$2" ;;
        *) args+=("$1" "$2") ;;
      esac
      shift ;;
    --pipeline-check|--verify) args+=("$1") ;;
    *) echo "Unknown YOLOv8n test option: $1" >&2; exit 2 ;;
  esac
  shift
done

for artifact in "${MODEL}" "${WEIGHTS_DIR}"/{bt,bias,dfl}.bin; do
  [[ -s "${artifact}" ]] || { echo "Missing ${artifact}; run tests/operators/yolov8n/prepare.sh first" >&2; exit 1; }
done
if [[ -n "${image_dir}" ]]; then
  [[ -z "${image}" ]] || { echo "Choose --image or --image-dir, not both" >&2; exit 2; }
  args+=(--image-dir "${image_dir}")
  result_dir="${MODEL_DIR}/batch-results"
else
  image="${image:-${DAYAN_YOLO_IMAGE:-${ROOT_DIR}/tests/assets/bus.jpg}}"
  args+=(--image "${image}")
  image_name="$(basename -- "${image%.*}")"
  result_dir="${MODEL_DIR}/images/${image_name}/results"
fi

"${BUILD_DIR}/test_dayan_yolov8n" --model "${MODEL}" \
  --plugin "${BUILD_DIR}/libdayan_ep.so" --yolov8n-fp16-dir "${WEIGHTS_DIR}" \
  --results-json "${result_dir}/results.json" --metadata-json "${result_dir}/image_meta.json" "${args[@]}"
"${PYTHON}" "${ROOT_DIR}/tools/yolov8n_image.py" draw \
  --model "${MODEL}" --metadata "${result_dir}/image_meta.json" \
  --results "${result_dir}/results.json" --output-dir "${result_dir}"
