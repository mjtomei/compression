#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <SESSION_NAME> <ARMS_CSV> <LOCAL_OUT_JSON>"
    exit 1
fi

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION="$1"
ARMS_CSV="$2"
LOCAL_OUT="$3"
BASE_SCRIPT="/home/matt/compression/exp_45m_f3_fullctx_4k.py"
V2_SCRIPT="/home/matt/compression/exp_45m_f3_131k_v2.py"
SCRIPT="/home/matt/compression/exp_45m_f3_highrecall_baselines.py"
REMOTE_OUT="/content/exp_45m_f3_highrecall_results.json"
mkdir -p "$(dirname "$LOCAL_OUT")"

HEALTH_PY="$(mktemp /tmp/colab_health_XXXX.py)"
cat > "$HEALTH_PY" <<'PYEOF'
import torch
print("KERNEL_OK", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB", flush=True)
PYEOF

SETUP_PY="$(mktemp /tmp/colab_setup_XXXX.py)"
cat > "$SETUP_PY" <<'PYEOF'
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets", "tokenizers"])
print("SETUP_OK", flush=True)
PYEOF

RUN_PY="$(mktemp /tmp/colab_run_XXXX.py)"
cat > "$RUN_PY" <<PYEOF
import os, sys, runpy
if "/content" not in sys.path:
    sys.path.insert(0, "/content")
os.environ["HIGHRECALL_ARMS"] = "${ARMS_CSV}"
os.environ["HIGHRECALL_RESULTS_PATH"] = "${REMOTE_OUT}"
runpy.run_path("/content/exp_45m_f3_highrecall_baselines.py", run_name="__main__")
PYEOF

STARTED=0
cleanup() {
    set +e
    rm -f "$HEALTH_PY" "$SETUP_PY" "$RUN_PY"
    if [ "$STARTED" -eq 1 ]; then
        echo "[cleanup:$SESSION] Downloading results (if present)..."
        timeout 60 "$COLAB" --auth=adc download -s "$SESSION" "$REMOTE_OUT" "$LOCAL_OUT" 2>&1 || true
        echo "[cleanup:$SESSION] Stopping Colab session $SESSION..."
        timeout 60 "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
    fi
    echo "[cleanup:$SESSION] Checking Colab usage..."
    "$COLAB" --auth=adc usage 2>&1 || true
}
trap cleanup EXIT

echo "[launch:$SESSION] Allocating Colab GPU session (A100 -> L4 -> A100 -> L4)..."
for GPU in A100 L4 A100 L4; do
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

echo "[launch:$SESSION] Uploading base + v2 + highrecall scripts..."
"$COLAB" --auth=adc upload -s "$SESSION" "$BASE_SCRIPT" /content/exp_45m_f3_fullctx_4k.py
"$COLAB" --auth=adc upload -s "$SESSION" "$V2_SCRIPT" /content/exp_45m_f3_131k_v2.py
"$COLAB" --auth=adc upload -s "$SESSION" "$SCRIPT" /content/exp_45m_f3_highrecall_baselines.py

if [ -f "$LOCAL_OUT" ]; then
    echo "[launch:$SESSION] Uploading existing partial results for resume..."
    "$COLAB" --auth=adc upload -s "$SESSION" "$LOCAL_OUT" "$REMOTE_OUT" || true
fi

echo "[launch:$SESSION] Executing highrecall arms=[$ARMS_CSV] (timeout=1800s per output)..."
"$COLAB" --auth=adc exec -s "$SESSION" --timeout 1800 -f "$RUN_PY"
echo "[launch:$SESSION] Execution finished cleanly!"
