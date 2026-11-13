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

# RTL backend: TestCluster + dayan_server.
set -u
: "${RTLSIM_ROOT:?set RTLSIM_ROOT to the npu-cluster-sim repository root}"
: "${DAYAN_ROOT:?set DAYAN_ROOT to the dayan-base repository root}"
TC_SESSION="${DAYAN_TC_SESSION:-sim}"
DAYAN_SERVER_SOCKET="${DAYAN_SERVER_SOCKET:-${TMPDIR:-/tmp}/dayan-server.sock}"
DAYAN_SERVER_LOG="${RTLSIM_ROOT}/logs/TestCluster.log"
tmux kill-session -t "${TC_SESSION}" 2>/dev/null; sleep 1
tmux new-session -d -s "${TC_SESSION}" -x 210 -y 52 -c "${RTLSIM_ROOT}" \
    "./TestCluster --socket '${DAYAN_SERVER_SOCKET}' \
    --firmware '${DAYAN_ROOT}/build/device/npu-os.elf' \
    --api-elf '${DAYAN_ROOT}/build/device/npu-os-api.elf'"
for i in $(seq 1 200); do
    sleep 3
    [ -S "${DAYAN_SERVER_SOCKET}" ] && grep -q "Embedded Dayan ready" "${DAYAN_SERVER_LOG}" 2>/dev/null && break
done
if [ -S "${DAYAN_SERVER_SOCKET}" ] && grep -q "Embedded Dayan ready" "${DAYAN_SERVER_LOG}" 2>/dev/null; then
    tmux send-keys -t "${TC_SESSION}" "c" Enter
    echo "READY  周期读数: tmux capture-pane -t ${TC_SESSION} -p | grep -oE \"Cycl[e]*[0-9]+\" | tail -1"
else
    echo "FAIL: server socket 未出现,看 ${DAYAN_SERVER_LOG}"; exit 1
fi
