#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <SESSION_BASE> <ARM_NAME> <LOCAL_OUT_JSON> [GPU_LIST]"
    exit 1
fi

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION_BASE="$1"
ARM_NAME="$2"
LOCAL_OUT="$3"
GPU_LIST="${4:-A100 H100 G4}"

TOKENIZER_GZ="/home/matt/compression/data_150m_1b/bpe32k.json.gz"
BUILD_SCRIPT="/home/matt/compression/build_dataset_150m_1b.py"
SCRIPT="/home/matt/compression/exp_600m_f3_scaleup.py"
REMOTE_OUT="/content/exp_600m_scaleup_results.json"
LOCAL_CKPT_DIR="/home/matt/compression/checkpoints_600m"
CKPT_FILE="ckpt_600m_${ARM_NAME}.pt"

STAGE1_TOKENS="${SCALE600M_STAGE1_TOKENS:-900000000}"
STAGE2_TOKENS="${SCALE600M_STAGE2_TOKENS:-100000000}"
MAX_HOURS="${SCALE600M_MAX_HOURS:-14.0}"
MAX_CHUNKS="${SCALE600M_MAX_CHUNKS:-6}"

# Full 1.0B unique tokens on Colab (exact bit-identical fw_val & code_val!)
FW_4K="${SCALE600M_FW_4K:-585000000}"
CD_4K="${SCALE600M_CD_4K:-288000000}"
FW_16K="${SCALE600M_FW_16K:-65000000}"
CD_16K="${SCALE600M_CD_16K:-30000000}"

mkdir -p "$(dirname "$LOCAL_OUT")" "$LOCAL_CKPT_DIR"

HEALTH_PY="$(mktemp /tmp/colab600m_health_XXXX.py)"
cat > "$HEALTH_PY" <<'PYEOF'
import torch
print("KERNEL_OK", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB", flush=True)
PYEOF

SETUP_PY="$(mktemp /tmp/colab600m_setup_XXXX.py)"
cat > "$SETUP_PY" <<'PYEOF'
import os, subprocess, sys
os.makedirs("/content/data_150m_1b", exist_ok=True)
os.makedirs("/content/checkpoints_600m", exist_ok=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets", "tokenizers"])
print("SETUP_OK", flush=True)
PYEOF

DATA_PY="$(mktemp /tmp/colab600m_data_XXXX.py)"
cat > "$DATA_PY" <<PYEOF
import os, runpy
os.environ["SCALE150M_DATA_DIR"] = "/content/data_150m_1b"
os.environ["SCALE150M_FW_4K"] = "${FW_4K}"
os.environ["SCALE150M_CD_4K"] = "${CD_4K}"
os.environ["SCALE150M_FW_16K"] = "${FW_16K}"
os.environ["SCALE150M_CD_16K"] = "${CD_16K}"
runpy.run_path("/content/build_dataset_150m_1b.py", run_name="__main__")
PYEOF

RUN_PY="$(mktemp /tmp/colab600m_run_XXXX.py)"
cat > "$RUN_PY" <<PYEOF
import os, sys, runpy, torch
if "/content" not in sys.path:
    sys.path.insert(0, "/content")
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
os.environ["SCALE600M_DATA_DIR"] = "/content/data_150m_1b"
os.environ["SCALE600M_RESULTS_PATH"] = "${REMOTE_OUT}"
os.environ["SCALE600M_CKPT_DIR"] = "/content/checkpoints_600m"
os.environ["SCALE600M_ARMS"] = "${ARM_NAME}"
os.environ["SCALE600M_STAGE1_TOKENS"] = "${STAGE1_TOKENS}"
os.environ["SCALE600M_STAGE2_TOKENS"] = "${STAGE2_TOKENS}"
os.environ["SCALE600M_MAX_HOURS"] = "${MAX_HOURS}"
os.environ["SCALE600M_SFT_STEPS"] = "140"
# Auto-tune 0.6B MB/GA/ckpt cleanly to A100-40GB vs H100/A100-80GB!
if vram_gb >= 70.0:
    os.environ["SCALE600M_MB_S1"] = "4"
    os.environ["SCALE600M_GA_S1"] = "8"
    os.environ["SCALE600M_CKPT_S1"] = "0"
    os.environ["SCALE600M_MB_S2"] = "1"
    os.environ["SCALE600M_GA_S2"] = "8"
    os.environ["SCALE600M_CKPT_S2"] = "1"
elif vram_gb >= 35.0:
    os.environ["SCALE600M_MB_S1"] = "2"
    os.environ["SCALE600M_GA_S1"] = "16"
    os.environ["SCALE600M_CKPT_S1"] = "1"
    os.environ["SCALE600M_MB_S2"] = "1"
    os.environ["SCALE600M_GA_S2"] = "8"
    os.environ["SCALE600M_CKPT_S2"] = "1"
else:
    os.environ["SCALE600M_MB_S1"] = "1"
    os.environ["SCALE600M_GA_S1"] = "32"
    os.environ["SCALE600M_CKPT_S1"] = "1"
    os.environ["SCALE600M_MB_S2"] = "1"
    os.environ["SCALE600M_GA_S2"] = "8"
    os.environ["SCALE600M_CKPT_S2"] = "1"
print(f"[colab600m-autotune] VRAM={vram_gb:.1f}GB -> MB_S1={os.environ['SCALE600M_MB_S1']} GA_S1={os.environ['SCALE600M_GA_S1']} CKPT_S1={os.environ['SCALE600M_CKPT_S1']}", flush=True)
try:
    runpy.run_path("/content/exp_600m_f3_scaleup.py", run_name="__main__")
except SystemExit as e:
    if e.code == 42:
        print("CLEAN_CHUNK_HANDOFF_42", flush=True)
    else:
        raise
PYEOF

ACTIVE_SESSION=""
cleanup() {
    set +e
    rm -f "$HEALTH_PY" "$SETUP_PY" "$DATA_PY" "$RUN_PY"
    if [ -n "$ACTIVE_SESSION" ]; then
        echo "[cleanup:$ACTIVE_SESSION] Downloading results & checkpoint (if present)..."
        timeout 120 "$COLAB" --auth=adc download -s "$ACTIVE_SESSION" "$REMOTE_OUT" "$LOCAL_OUT" 2>&1 || true
        if [ ! -f "$LOCAL_OUT" ]; then
            timeout 1800 "$COLAB" --auth=adc download -s "$ACTIVE_SESSION" "/content/checkpoints_600m/${CKPT_FILE}" "${LOCAL_CKPT_DIR}/${CKPT_FILE}" 2>&1 || true
        fi
        echo "[cleanup:$ACTIVE_SESSION] Stopping Colab session $ACTIVE_SESSION..."
        timeout 60 "$COLAB" --auth=adc stop -s "$ACTIVE_SESSION" 2>&1 || true
        ACTIVE_SESSION=""
    fi
    echo "[cleanup:$SESSION_BASE] Checking Colab usage..."
    "$COLAB" --auth=adc usage 2>&1 || true
}
trap cleanup EXIT

for CHUNK in $(seq 1 "$MAX_CHUNKS"); do
    if [ -f "$LOCAL_OUT" ]; then
        echo "[launch:$SESSION_BASE] Final results already exist at $LOCAL_OUT! Done."
        exit 0
    fi
    SESSION="${SESSION_BASE}_c${CHUNK}"
    echo "=================================================================="
    echo "[launch:$SESSION] Chunk ${CHUNK}/${MAX_CHUNKS} for ${ARM_NAME} ($GPU_LIST)..."
    echo "=================================================================="

    ALLOCATED=0
    for ROUND in $(seq 1 36); do
        for GPU in $GPU_LIST; do
            echo "[launch:$SESSION] Round $ROUND requesting --gpu $GPU..."
            if "$COLAB" --auth=adc new -s "$SESSION" --gpu "$GPU"; then
                ACTIVE_SESSION="$SESSION"
                sleep 5
                OK=0
                for ATTEMPT in 1 2; do
                    if timeout 45 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 35 -f "$HEALTH_PY"; then
                        OK=1
                        break
                    fi
                    sleep 5
                done
                if [ "$OK" -eq 1 ]; then
                    ALLOCATED=1
                    echo "[launch:$SESSION] Verified healthy $GPU session!"
                    break
                else
                    echo "[launch:$SESSION] $GPU proxy/kernel unhealthy, stopping..."
                    timeout 30 "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
                    ACTIVE_SESSION=""
                fi
            else
                echo "[launch:$SESSION] $GPU unavailable, trying next..."
            fi
        done
        if [ "$ALLOCATED" -eq 1 ]; then
            break
        fi
        echo "[launch:$SESSION] All GPUs busy in round $ROUND; sleeping 60s before retry..."
        sleep 60
    done

    if [ "$ALLOCATED" -ne 1 ]; then
        echo "[launch:$SESSION] ERROR: Could not allocate a GPU after 36 rounds!"
        exit 1
    fi

    echo "[launch:$SESSION] Installing datasets & tokenizers..."
    "$COLAB" --auth=adc exec -s "$SESSION" --timeout 300 -f "$SETUP_PY"

    echo "[launch:$SESSION] Uploading compressed tokenizer (418KB) + builder + 0.6B script..."
    UPLOAD_OK=1
    for PAIR in "${TOKENIZER_GZ}:/content/data_150m_1b/bpe32k.json.gz" "${BUILD_SCRIPT}:/content/build_dataset_150m_1b.py" "${SCRIPT}:/content/exp_600m_f3_scaleup.py"; do
        SRC="${PAIR%%:*}"
        DST="${PAIR#*:}"
        F_OK=0
        for UTRY in 1 2 3; do
            if timeout 120 "$COLAB" --auth=adc upload -s "$SESSION" "$SRC" "$DST"; then
                F_OK=1
                break
            fi
            echo "[launch:$SESSION] Retry $UTRY uploading $(basename "$SRC")..."
            sleep 5
        done
        if [ "$F_OK" -ne 1 ]; then
            UPLOAD_OK=0
            break
        fi
    done
    if [ "$UPLOAD_OK" -ne 1 ]; then
        echo "[launch:$SESSION] Small-file upload failed; stopping $SESSION and retrying next chunk..."
        timeout 60 "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
        ACTIVE_SESSION=""
        sleep 15
        continue
    fi
    UNZIP_PY="$(mktemp /tmp/colab600m_unzip_XXXX.py)"
    cat > "$UNZIP_PY" <<'PYEOF'
import gzip, shutil
with gzip.open("/content/data_150m_1b/bpe32k.json.gz", "rb") as fin, open("/content/data_150m_1b/bpe32k.json", "wb") as fout:
    shutil.copyfileobj(fin, fout)
print("TOKENIZER_READY", flush=True)
PYEOF
    "$COLAB" --auth=adc exec -s "$SESSION" --timeout 60 -f "$UNZIP_PY"
    rm -f "$UNZIP_PY"

    if [ -f "${LOCAL_CKPT_DIR}/${CKPT_FILE}" ]; then
        CKPT_LOCAL="${LOCAL_CKPT_DIR}/${CKPT_FILE}"
        LOCAL_SHA=$(sha256sum "$CKPT_LOCAL" | awk '{print $1}')
        echo "[launch:$SESSION] Fast-uploading checkpoint ${CKPT_FILE} (sha256=${LOCAL_SHA:0:12}) via adaptive parallel chunks..."
        if ! timeout 1800 /home/matt/compression/.colab_venv/bin/python /home/matt/compression/colab_fast_upload.py "$SESSION" "$CKPT_LOCAL" "/content/checkpoints_600m"; then
            echo "[launch:$SESSION] Upload failed (VM/proxy dropped); stopping $SESSION and retrying next chunk..."
            timeout 60 "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
            ACTIVE_SESSION=""
            sleep 15
            continue
        fi
        REASM_PY="$(mktemp /tmp/colab600m_reasm_XXXX.py)"
        cat > "$REASM_PY" <<PYEOF
import glob, hashlib, os
parts = sorted(glob.glob("/content/checkpoints_600m/part_*"))
assert len(parts) > 0, "No uploaded checkpoint parts found!"
out_path = "/content/checkpoints_600m/${CKPT_FILE}"
h = hashlib.sha256()
with open(out_path, "wb") as out:
    for p in parts:
        with open(p, "rb") as f:
            while True:
                buf = f.read(16 * 1024 * 1024)
                if not buf:
                    break
                out.write(buf)
                h.update(buf)
        os.remove(p)
got = h.hexdigest()
exp = "${LOCAL_SHA}"
assert got == exp, f"SHA256 mismatch: {got} != {exp}"
print(f"CKPT_UPLOAD_VERIFIED {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB, {len(parts)} parts, sha256={got[:12]})", flush=True)
PYEOF
        "$COLAB" --auth=adc exec -s "$SESSION" --timeout 600 -f "$REASM_PY"
        rm -f "$REASM_PY"
    fi

    echo "[launch:$SESSION] Building bit-exact 1.0B dataset locally on Colab..."
    "$COLAB" --auth=adc exec -s "$SESSION" --timeout 2400 -f "$DATA_PY"

    echo "[launch:$SESSION] Running 0.6B arm=[$ARM_NAME] chunk ${CHUNK} DETACHED (WebSocket-proof, MAX_HOURS=${MAX_HOURS}h)..."
    DETACH_PY="$(mktemp /tmp/colab600m_detach_XXXX.py)"
    POLL_PY="$(mktemp /tmp/colab600m_poll_XXXX.py)"
    cat > "$DETACH_PY" <<PYEOF
import os, subprocess, sys, torch
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
gpu_name = torch.cuda.get_device_name(0)
if vram_gb >= 70.0:
    mb_s1, ga_s1, ckpt_s1 = "4", "8", "0"
elif vram_gb >= 35.0:
    mb_s1, ga_s1, ckpt_s1 = "2", "16", "1"
else:
    mb_s1, ga_s1, ckpt_s1 = "1", "32", "1"
env = os.environ.copy()
env.update({
    "PYTHONUNBUFFERED": "1",
    "PYTHONPATH": "/content",
    "SCALE600M_DATA_DIR": "/content/data_150m_1b",
    "SCALE600M_RESULTS_PATH": "${REMOTE_OUT}",
    "SCALE600M_CKPT_DIR": "/content/checkpoints_600m",
    "SCALE600M_ARMS": "${ARM_NAME}",
    "SCALE600M_STAGE1_TOKENS": "${STAGE1_TOKENS}",
    "SCALE600M_STAGE2_TOKENS": "${STAGE2_TOKENS}",
    "SCALE600M_MAX_HOURS": "${MAX_HOURS}",
    "SCALE600M_SFT_STEPS": "140",
    "SCALE600M_MB_S1": mb_s1,
    "SCALE600M_GA_S1": ga_s1,
    "SCALE600M_CKPT_S1": ckpt_s1,
    "SCALE600M_MB_S2": "1",
    "SCALE600M_GA_S2": "8",
    "SCALE600M_CKPT_S2": "1",
})
for p in ("/content/train_detached.log", "/content/train_detached.done", "/content/train_detached.pid"):
    if os.path.exists(p):
        os.remove(p)
cmd = [
    "/bin/bash", "-c",
    f"{sys.executable} /content/exp_600m_f3_scaleup.py > /content/train_detached.log 2>&1; echo \$? > /content/train_detached.done"
]
proc = subprocess.Popen(cmd, env=env, start_new_session=True)
with open("/content/train_detached.pid", "w") as f:
    f.write(str(proc.pid))
print(f"[colab600m-detached] pid={proc.pid} GPU={gpu_name} ({vram_gb:.1f}GB) -> MB_S1={mb_s1} GA_S1={ga_s1} CKPT_S1={ckpt_s1}", flush=True)
PYEOF
    cat > "$POLL_PY" <<'PYEOF'
import os
pid = int(open("/content/train_detached.pid").read().strip()) if os.path.exists("/content/train_detached.pid") else -1
alive = False
if pid > 0:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
done = open("/content/train_detached.done").read().strip() if os.path.exists("/content/train_detached.done") else ""
lines = []
if os.path.exists("/content/train_detached.log"):
    with open("/content/train_detached.log", "r", errors="replace") as f:
        lines = f.readlines()[-8:]
print(f"POLL alive={alive} done={done!r}", flush=True)
for ln in lines:
    print("  | " + ln.rstrip(), flush=True)
PYEOF
    "$COLAB" --auth=adc exec -s "$SESSION" --timeout 120 -f "$DETACH_PY"
    rm -f "$DETACH_PY"
    CONSEC_FAIL=0
    RC=0
    while true; do
        sleep 120
        set +e
        POUT=$(timeout 60 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 45 -f "$POLL_PY" 2>&1)
        PRC=$?
        set -e
        if [ "$PRC" -eq 0 ]; then
            CONSEC_FAIL=0
            echo "---- [$(date -u +%H:%M:%S)] $SESSION ----"
            echo "$POUT"
            if echo "$POUT" | grep -q "POLL alive=False"; then
                RC=$(echo "$POUT" | sed -n "s/.*done='\([0-9]*\)'.*/\1/p" | head -n 1)
                RC="${RC:-0}"
                break
            fi
            if echo "$POUT" | grep -qE "done='[0-9]+'"; then
                RC=$(echo "$POUT" | sed -n "s/.*done='\([0-9]*\)'.*/\1/p" | head -n 1)
                RC="${RC:-0}"
                break
            fi
        else
            CONSEC_FAIL=$((CONSEC_FAIL + 1))
            echo "[$(date -u +%H:%M:%S)] Poll blip #$CONSEC_FAIL on $SESSION (WebSocket transient; VM keeps training)..."
            if [ "$CONSEC_FAIL" -ge 15 ]; then
                echo "[launch:$SESSION] 15 consecutive poll failures (30 min); assuming Colab VM terminated."
                RC=1
                break
            fi
        fi
    done
    rm -f "$POLL_PY"
    echo "[launch:$SESSION] Chunk ${CHUNK} finished with rc=${RC}"

    echo "[launch:$SESSION] Downloading results or checkpoint..."
    timeout 120 "$COLAB" --auth=adc download -s "$SESSION" "$REMOTE_OUT" "$LOCAL_OUT" 2>&1 || true
    if [ ! -f "$LOCAL_OUT" ]; then
        timeout 1800 "$COLAB" --auth=adc download -s "$SESSION" "/content/checkpoints_600m/${CKPT_FILE}" "${LOCAL_CKPT_DIR}/${CKPT_FILE}" 2>&1 || true
    fi

    echo "[launch:$SESSION] Stopping Colab session $SESSION..."
    timeout 60 "$COLAB" --auth=adc stop -s "$SESSION" 2>&1 || true
    ACTIVE_SESSION=""
    "$COLAB" --auth=adc usage 2>&1 || true

    if [ -f "$LOCAL_OUT" ]; then
        echo "[launch:$SESSION_BASE] SUCCESS: Final results saved to $LOCAL_OUT!"
        exit 0
    fi
    echo "[launch:$SESSION_BASE] Continuing to next chunk in 15s (resuming from ${LOCAL_CKPT_DIR}/${CKPT_FILE})..."
    sleep 15
done

echo "[launch:$SESSION_BASE] Reached MAX_CHUNKS=${MAX_CHUNKS} without final JSON!"
exit 1
