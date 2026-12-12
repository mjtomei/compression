#!/usr/bin/env bash
set -euo pipefail

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION="hf_wstruct_llm1"
SCRIPT="/home/matt/compression/colab_stdllm_study.py"
AC_C="/home/matt/compression/arith_coder.c"
REMOTE_OUT="/content/stdllm_bf16_results.json"
LOCAL_OUT="/home/matt/compression/results/stdllm_bf16_results.json"
STARTED=0

cleanup() {
    set +e
    if [ "$STARTED" -eq 1 ]; then
        echo "[cleanup] Downloading results (if present)..."
        "$COLAB" --auth=adc download -s "$SESSION" "$REMOTE_OUT" "$LOCAL_OUT" 2>&1 || true
        echo "[cleanup] Stopping Colab session $SESSION..."
        "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
    fi
}
trap cleanup EXIT

echo "[launch] Trying to allocate GPU session $SESSION (A100 -> L4 -> G4)..."
for GPU in A100 L4 G4; do
    echo "[launch] Requesting --gpu $GPU..."
    if "$COLAB" --auth=adc new -s "$SESSION" --gpu "$GPU"; then
        STARTED=1
        sleep 8
        OK=0
        for ATTEMPT in 1 2 3; do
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
            "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
            STARTED=0
        fi
    fi
done

if [ "$STARTED" -ne 1 ]; then
    echo "[launch] ERROR: Could not allocate a healthy GPU runtime!"
    exit 1
fi

echo "[launch] Uploading arith_coder.c..."
"$COLAB" --auth=adc upload -s "$SESSION" "$AC_C" "/content/arith_coder.c"

echo "[launch] Executing $SCRIPT on $SESSION (timeout=3600s)..."
"$COLAB" --auth=adc exec -s "$SESSION" --timeout 3600 -f "$SCRIPT"
echo "[launch] Execution finished cleanly!"
