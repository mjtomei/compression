#!/usr/bin/env bash
# WebSocket-proof detached runner on an ALREADY-ALLOCATED Colab session.
# Launches dataset build + 0.6B training detached via subprocess on the Colab VM,
# then polls the remote log every 90s so WebSocket blinks NEVER interrupt training!
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <SESSION> <ARM_NAME> <LOCAL_OUT_JSON> [MAX_HOURS]"
    exit 1
fi

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION="$1"
ARM_NAME="$2"
LOCAL_OUT="$3"
MAX_HOURS="${4:-13.5}"

REMOTE_OUT="/content/exp_600m_scaleup_results.json"
LOCAL_CKPT_DIR="/home/matt/compression/checkpoints_600m"
CKPT_FILE="ckpt_600m_${ARM_NAME}.pt"
REMOTE_LOG="/content/run_${ARM_NAME}.log"
REMOTE_DONE="/content/run_${ARM_NAME}.done"
REMOTE_PID="/content/run_${ARM_NAME}.pid"

mkdir -p "$(dirname "$LOCAL_OUT")" "$LOCAL_CKPT_DIR"

LAUNCH_PY="$(mktemp /tmp/colab_detach_launch_XXXX.py)"
POLL_PY="$(mktemp /tmp/colab_detach_poll_XXXX.py)"

cat > "$LAUNCH_PY" <<PYEOF
import os, subprocess, sys, torch

# Clean any stray uploaded parts from earlier attempts
for f in os.listdir("/content/checkpoints_600m"):
    if f.startswith("part_") or f.startswith("_ipv4"):
        try:
            os.remove(os.path.join("/content/checkpoints_600m", f))
        except OSError:
            pass

vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
gpu_name = torch.cuda.get_device_name(0)
if vram_gb >= 70.0:
    mb_s1, ga_s1, ckpt_s1 = "4", "8", "0"
elif vram_gb >= 35.0:
    mb_s1, ga_s1, ckpt_s1 = "2", "16", "1"
else:
    mb_s1, ga_s1, ckpt_s1 = "1", "32", "1"

script_body = f'''#!/usr/bin/env bash
set -uo pipefail
export PYTHONUNBUFFERED=1
export SCALE150M_DATA_DIR=/content/data_150m_1b
export SCALE150M_FW_4K=585000000
export SCALE150M_CD_4K=288000000
export SCALE150M_FW_16K=65000000
export SCALE150M_CD_16K=30000000
export SCALE600M_DATA_DIR=/content/data_150m_1b
export SCALE600M_RESULTS_PATH=${REMOTE_OUT}
export SCALE600M_CKPT_DIR=/content/checkpoints_600m
export SCALE600M_ARMS=${ARM_NAME}
export SCALE600M_STAGE1_TOKENS=900000000
export SCALE600M_STAGE2_TOKENS=100000000
export SCALE600M_MAX_HOURS=${MAX_HOURS}
export SCALE600M_SFT_STEPS=140
export SCALE600M_MB_S1={mb_s1}
export SCALE600M_GA_S1={ga_s1}
export SCALE600M_CKPT_S1={ckpt_s1}
export SCALE600M_MB_S2=1
export SCALE600M_GA_S2=8
export SCALE600M_CKPT_S2=1

echo "[detached] GPU={gpu_name} ({vram_gb:.1f}GB) -> MB_S1={mb_s1} GA_S1={ga_s1} CKPT_S1={ckpt_s1}"
if [ ! -f /content/data_150m_1b/train_l16384.bin ]; then
    echo "[detached] Building 1.0B dataset..."
    {sys.executable} /content/build_dataset_150m_1b.py
    RC_DATA=\$?
    if [ "\$RC_DATA" -ne 0 ]; then
        echo "DATA_FAILED:\$RC_DATA" > ${REMOTE_DONE}
        exit \$RC_DATA
    fi
fi

echo "[detached] Launching 0.6B arm=${ARM_NAME} (MAX_HOURS=${MAX_HOURS})..."
{sys.executable} /content/exp_600m_f3_scaleup.py
RC=\$?
echo "[detached] Training exited with rc=\$RC"
echo "EXIT:\$RC" > ${REMOTE_DONE}
exit 0
'''

with open("/content/run_detached.sh", "w") as f:
    f.write(script_body)
os.chmod("/content/run_detached.sh", 0o755)
for p in ("${REMOTE_DONE}", "${REMOTE_LOG}"):
    if os.path.exists(p):
        os.remove(p)

log_f = open("${REMOTE_LOG}", "wb")
proc = subprocess.Popen(
    ["/bin/bash", "/content/run_detached.sh"],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
with open("${REMOTE_PID}", "w") as f:
    f.write(str(proc.pid))
print(f"DETACHED_STARTED pid={proc.pid} gpu={gpu_name} vram={vram_gb:.1f}GB", flush=True)
PYEOF

cat > "$POLL_PY" <<PYEOF
import os, sys
pid = int(open("${REMOTE_PID}").read().strip()) if os.path.exists("${REMOTE_PID}") else -1
alive = False
if pid > 0:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
done = open("${REMOTE_DONE}").read().strip() if os.path.exists("${REMOTE_DONE}") else ""
tail_lines = []
if os.path.exists("${REMOTE_LOG}"):
    with open("${REMOTE_LOG}", "r", errors="replace") as f:
        tail_lines = f.readlines()[-12:]
print(f"POLL_STATUS alive={alive} done={done!r}", flush=True)
for ln in tail_lines:
    print("  | " + ln.rstrip(), flush=True)
PYEOF

cleanup() {
    rm -f "$LAUNCH_PY" "$POLL_PY"
}
trap cleanup EXIT

echo "[detached:$SESSION] Starting detached 0.6B arm=${ARM_NAME} (MAX_HOURS=${MAX_HOURS}h)..."
"$COLAB" --auth=adc exec -s "$SESSION" --timeout 120 -f "$LAUNCH_PY"

CONSEC_FAIL=0
while true; do
    sleep 90
    OUT=""
    if OUT=$(timeout 60 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 45 -f "$POLL_PY" 2>&1); then
        CONSEC_FAIL=0
        echo "---- [$(date -u +%H:%M:%S)] poll $SESSION ----"
        echo "$OUT"
        if echo "$OUT" | grep -q "POLL_STATUS alive=False"; then
            echo "[detached:$SESSION] Remote process finished!"
            break
        fi
        if echo "$OUT" | grep -q "done='EXIT:"; then
            echo "[detached:$SESSION] Remote done marker detected!"
            break
        fi
    else
        CONSEC_FAIL=$((CONSEC_FAIL + 1))
        echo "[$(date -u +%H:%M:%S)] Poll blip #$CONSEC_FAIL (WebSocket/network transient; VM keeps running)..."
        if [ "$CONSEC_FAIL" -ge 20 ]; then
            echo "[detached:$SESSION] 20 consecutive poll failures (30 min); assuming Colab VM terminated."
            break
        fi
    fi
done

echo "[detached:$SESSION] Downloading results & checkpoint..."
timeout 180 "$COLAB" --auth=adc download -s "$SESSION" "$REMOTE_OUT" "$LOCAL_OUT" 2>&1 || true
if [ ! -f "$LOCAL_OUT" ]; then
    timeout 1800 "$COLAB" --auth=adc download -s "$SESSION" "/content/checkpoints_600m/${CKPT_FILE}" "${LOCAL_CKPT_DIR}/${CKPT_FILE}" 2>&1 || true
fi

echo "[detached:$SESSION] Stopping Colab session $SESSION..."
timeout 60 "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
"$COLAB" --auth=adc usage 2>&1 || true

if [ -f "$LOCAL_OUT" ]; then
    echo "[detached:$SESSION] SUCCESS: Final results saved to $LOCAL_OUT!"
    exit 0
fi
echo "[detached:$SESSION] Chunk finished (checkpoint saved to ${LOCAL_CKPT_DIR}/${CKPT_FILE})."
exit 0
