#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <SESSION_NAME> <ARMS_CSV> <LOCAL_OUT_JSON> [GPU_LIST]"
    exit 1
fi

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION="$1"
ARMS_CSV="$2"
LOCAL_OUT="$3"
GPU_LIST="${4:-A100 H100 L4 A100}"

TOKENIZER="/home/matt/compression/data_150m_1b/bpe32k.json"
BUILD_SCRIPT="/home/matt/compression/build_dataset_150m_1b.py"
SCRIPT="/home/matt/compression/exp_150m_f3_scaleup.py"
REMOTE_OUT="/content/exp_150m_scaleup_results.json"
LOCAL_CKPT_DIR="/home/matt/compression/checkpoints_150m"
CKPT_FILE="ckpt_150m_${ARMS_CSV}.pt"
mkdir -p "$LOCAL_CKPT_DIR"

STAGE1_TOKENS="${SCALE150M_STAGE1_TOKENS:-450000000}"
STAGE2_TOKENS="${SCALE150M_STAGE2_TOKENS:-50000000}"
FW_4K="${SCALE150M_FW_4K:-315000000}"
CD_4K="${SCALE150M_CD_4K:-155000000}"
FW_16K="${SCALE150M_FW_16K:-38000000}"
CD_16K="${SCALE150M_CD_16K:-18000000}"

mkdir -p "$(dirname "$LOCAL_OUT")"

HEALTH_PY="$(mktemp /tmp/colab150m_health_XXXX.py)"
cat > "$HEALTH_PY" <<'PYEOF'
import torch
print("KERNEL_OK", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB", flush=True)
PYEOF

SETUP_PY="$(mktemp /tmp/colab150m_setup_XXXX.py)"
cat > "$SETUP_PY" <<'PYEOF'
import os, subprocess, sys
os.makedirs("/content/data_150m_1b", exist_ok=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets", "tokenizers"])
print("SETUP_OK", flush=True)
PYEOF

DATA_PY="$(mktemp /tmp/colab150m_data_XXXX.py)"
cat > "$DATA_PY" <<PYEOF
import os, runpy
os.environ["SCALE150M_DATA_DIR"] = "/content/data_150m_1b"
os.environ["SCALE150M_FW_4K"] = "${FW_4K}"
os.environ["SCALE150M_CD_4K"] = "${CD_4K}"
os.environ["SCALE150M_FW_16K"] = "${FW_16K}"
os.environ["SCALE150M_CD_16K"] = "${CD_16K}"
runpy.run_path("/content/build_dataset_150m_1b.py", run_name="__main__")
PYEOF

RUN_PY="$(mktemp /tmp/colab150m_run_XXXX.py)"
cat > "$RUN_PY" <<PYEOF
import os, sys, runpy, torch
if "/content" not in sys.path:
    sys.path.insert(0, "/content")
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
os.environ["SCALE150M_DATA_DIR"] = "/content/data_150m_1b"
os.environ["SCALE150M_RESULTS_PATH"] = "${REMOTE_OUT}"
os.environ["SCALE150M_CKPT_DIR"] = "/content/checkpoints_150m"
os.environ["SCALE150M_ARMS"] = "${ARMS_CSV}"
os.environ["SCALE150M_STAGE1_TOKENS"] = "${STAGE1_TOKENS}"
os.environ["SCALE150M_STAGE2_TOKENS"] = "${STAGE2_TOKENS}"
os.environ["SCALE150M_SFT_STEPS"] = "${SFT_STEPS:-140}"
# Auto-tune MB/GA/ckpt to VRAM so A100/H100 fly at full speed and L4 never OOMs!
if vram_gb >= 70.0:
    os.environ["SCALE150M_MB_S1"] = "4"
    os.environ["SCALE150M_GA_S1"] = "4"
    os.environ["SCALE150M_CKPT_S1"] = "0"
elif vram_gb >= 35.0:
    os.environ["SCALE150M_MB_S1"] = "2"
    os.environ["SCALE150M_GA_S1"] = "8"
    os.environ["SCALE150M_CKPT_S1"] = "0"
else:
    os.environ["SCALE150M_MB_S1"] = "2"
    os.environ["SCALE150M_GA_S1"] = "8"
    os.environ["SCALE150M_CKPT_S1"] = "1"
os.environ["SCALE150M_MB_S2"] = "1"
os.environ["SCALE150M_GA_S2"] = "4"
os.environ["SCALE150M_CKPT_S2"] = "1"
print(f"[colab-autotune] VRAM={vram_gb:.1f}GB -> MB_S1={os.environ['SCALE150M_MB_S1']} GA_S1={os.environ['SCALE150M_GA_S1']} CKPT_S1={os.environ['SCALE150M_CKPT_S1']}", flush=True)
runpy.run_path("/content/exp_150m_f3_scaleup.py", run_name="__main__")
PYEOF

STARTED=0
cleanup() {
    set +e
    rm -f "$HEALTH_PY" "$SETUP_PY" "$DATA_PY" "$RUN_PY"
    if [ "$STARTED" -eq 1 ]; then
        echo "[cleanup:$SESSION] Downloading results & checkpoint (if present)..."
        timeout 60 "$COLAB" --auth=adc download -s "$SESSION" "$REMOTE_OUT" "$LOCAL_OUT" 2>&1 || true
        if [ ! -f "$LOCAL_OUT" ]; then
            timeout 180 "$COLAB" --auth=adc download -s "$SESSION" "/content/checkpoints_150m/${CKPT_FILE}" "${LOCAL_CKPT_DIR}/${CKPT_FILE}" 2>&1 || true
        fi
        echo "[cleanup:$SESSION] Stopping Colab session $SESSION..."
        timeout 60 "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
    fi
    echo "[cleanup:$SESSION] Checking Colab usage..."
    "$COLAB" --auth=adc usage 2>&1 || true
}
trap cleanup EXIT

echo "[launch:$SESSION] Allocating Colab GPU session ($GPU_LIST)..."
for GPU in $GPU_LIST; do
    echo "[launch:$SESSION] Requesting --gpu $GPU..."
    if "$COLAB" --auth=adc new -s "$SESSION" --gpu "$GPU"; then
        STARTED=1
        echo "[launch:$SESSION] Allocated $GPU; waiting 5s for proxy/TLS warmup..."
        sleep 5
        OK=0
        for ATTEMPT in 1 2; do
            echo "[launch:$SESSION] Kernel health check $ATTEMPT/2 on $GPU (45s cap)..."
            if timeout 45 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 35 -f "$HEALTH_PY"; then
                OK=1
                break
            fi
            sleep 5
        done
        if [ "$OK" -eq 1 ]; then
            echo "[launch:$SESSION] Verified healthy $GPU session!"
            break
        else
            echo "[launch:$SESSION] $GPU proxy/kernel unhealthy, stopping immediately and trying next tier..."
            timeout 30 "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
            STARTED=0
        fi
    else
        echo "[launch:$SESSION] $GPU unavailable, trying next tier..."
    fi
done

if [ "$STARTED" -ne 1 ]; then
    echo "[launch:$SESSION] ERROR: Could not allocate a healthy GPU runtime!"
    exit 1
fi

echo "[launch:$SESSION] Installing datasets & tokenizers..."
"$COLAB" --auth=adc exec -s "$SESSION" --timeout 300 -f "$SETUP_PY"

echo "[launch:$SESSION] Uploading tokenizer + builder + 150M scaleup script..."
"$COLAB" --auth=adc upload -s "$SESSION" "$TOKENIZER" /content/data_150m_1b/bpe32k.json
"$COLAB" --auth=adc upload -s "$SESSION" "$BUILD_SCRIPT" /content/build_dataset_150m_1b.py
"$COLAB" --auth=adc upload -s "$SESSION" "$SCRIPT" /content/exp_150m_f3_scaleup.py

if [ -f "$LOCAL_OUT" ]; then
    echo "[launch:$SESSION] Uploading existing partial results for resume..."
    "$COLAB" --auth=adc upload -s "$SESSION" "$LOCAL_OUT" "$REMOTE_OUT" || true
fi

if [ -f "${LOCAL_CKPT_DIR}/${CKPT_FILE}" ]; then
    echo "[launch:$SESSION] Uploading existing checkpoint ${CKPT_FILE} for seamless resume..."
    "$COLAB" --auth=adc exec -s "$SESSION" --timeout 60 -c "import os; os.makedirs('/content/checkpoints_150m', exist_ok=True)" || true
    "$COLAB" --auth=adc upload -s "$SESSION" "${LOCAL_CKPT_DIR}/${CKPT_FILE}" "/content/checkpoints_150m/${CKPT_FILE}" || true
fi

echo "[launch:$SESSION] Building bit-exact dataset locally on Colab (fast DC bandwidth)..."
"$COLAB" --auth=adc exec -s "$SESSION" --timeout 1800 -f "$DATA_PY"

echo "[launch:$SESSION] Executing 150M arms=[$ARMS_CSV] (timeout=2400s per output)..."
"$COLAB" --auth=adc exec -s "$SESSION" --timeout 2400 -f "$RUN_PY"
echo "[launch:$SESSION] Execution finished cleanly!"
