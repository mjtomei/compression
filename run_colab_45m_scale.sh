#!/usr/bin/env bash
set -euo pipefail

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION="hf_attn_45m_f3"
SCRIPT="/home/matt/compression/exp_45m_f3_recall_scale.py"
REMOTE_OUT="/content/exp_45m_f3_recall_scale_results.json"
LOCAL_OUT="/home/matt/compression/results/exp_45m_f3_recall_scale_results.json"
HEALTH_PY="$(mktemp /tmp/colab_health_XXXX.py)"
cat > "$HEALTH_PY" <<'PYEOF'
import torch
print("KERNEL_OK", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB", flush=True)
PYEOF
STARTED=0

cleanup() {
    set +e
    rm -f "$HEALTH_PY"
    if [ "$STARTED" -eq 1 ]; then
        echo "[cleanup] Downloading results (if present)..."
        "$COLAB" --auth=adc download -s "$SESSION" "$REMOTE_OUT" "$LOCAL_OUT" 2>&1 || true
        echo "[cleanup] Stopping Colab session $SESSION..."
        "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
    fi
    echo "[cleanup] Checking Colab usage..."
    "$COLAB" --auth=adc usage 2>&1 || true
}
trap cleanup EXIT

echo "[launch] Allocating Colab GPU session $SESSION (A100 -> L4 -> A100 -> L4)..."
for GPU in A100 L4 A100 L4; do
    echo "[launch] Requesting --gpu $GPU..."
    if "$COLAB" --auth=adc new -s "$SESSION" --gpu "$GPU"; then
        STARTED=1
        echo "[launch] Allocated $GPU; waiting 5s for proxy/TLS warmup..."
        sleep 5
        OK=0
        for ATTEMPT in 1 2; do
            echo "[launch] Kernel health check $ATTEMPT/2 on $GPU (45s cap)..."
            if timeout 45 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 35 -f "$HEALTH_PY"; then
                OK=1
                break
            fi
            sleep 5
        done
        if [ "$OK" -eq 1 ]; then
            echo "[launch] Verified healthy $GPU session: $SESSION"
            break
        else
            echo "[launch] $GPU proxy/kernel unhealthy, stopping immediately and trying next tier..."
            "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
            STARTED=0
        fi
    else
        echo "[launch] $GPU unavailable, trying next tier..."
    fi
done

if [ "$STARTED" -ne 1 ]; then
    echo "[launch] ERROR: Could not allocate a healthy GPU runtime!"
    exit 1
fi

echo "[launch] Executing $SCRIPT on $SESSION (timeout=1800s)..."
"$COLAB" --auth=adc exec -s "$SESSION" --timeout 1800 -f "$SCRIPT"
echo "[launch] Execution finished cleanly!"
