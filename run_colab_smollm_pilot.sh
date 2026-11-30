#!/usr/bin/env bash
set -euo pipefail

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION="hf_attn_pilot1"
SCRIPT="/home/matt/compression/colab_smollm_attn_pilot.py"
REMOTE_OUT="/content/smollm_attn_pilot_results.json"
LOCAL_OUT="/home/matt/compression/results/smollm_attn_pilot_results.json"
STARTED=0

cleanup() {
    set +e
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

echo "[launch] Trying to allocate GPU session $SESSION (L4 -> G4 -> T4 -> A100)..."
for GPU in L4 G4 T4 A100; do
    echo "[launch] Requesting --gpu $GPU..."
    if "$COLAB" --auth=adc new -s "$SESSION" --gpu "$GPU"; then
        STARTED=1
        echo "[launch] Allocated $GPU; waiting 8s for proxy/TLS warmup..."
        sleep 8
        OK=0
        for ATTEMPT in 1 2 3; do
            echo "[launch] Kernel health check $ATTEMPT/3 on $GPU..."
            if "$COLAB" --auth=adc exec -s "$SESSION" --timeout 60 "import torch; print('KERNEL_OK', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')"; then
                OK=1
                break
            fi
            sleep 8
        done
        if [ "$OK" -eq 1 ]; then
            echo "[launch] Verified healthy $GPU session: $SESSION"
            break
        else
            echo "[launch] $GPU kernel unhealthy after 3 checks, stopping and trying next tier..."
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
