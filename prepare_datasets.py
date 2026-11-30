#!/usr/bin/env python3
"""Prepare session history datasets + Magnifica humanitas calibration dataset,
and compute classical compression baselines (gzip -9, zstd -19, xz -9).
"""
import glob
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

DATA_DIR = Path("/home/matt/compression/data")
RESULTS_DIR = Path("/home/matt/compression/results")
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def extract_magnifica():
    pdf = os.environ.get("MAGNIFICA_PDF", "data/sources/magnifica_humanitas.pdf")
    out = DATA_DIR / "magnifica_humanitas.txt"
    txt = subprocess.check_output(["pdftotext", pdf, "-"]).decode("utf-8", errors="replace")
    # Light cleanup of form feeds / trailing spaces
    lines = [l.rstrip() for l in txt.replace("\x0c", "\n").splitlines()]
    cleaned = "\n".join(lines).strip() + "\n"
    out.write_bytes(cleaned.encode("utf-8"))
    return out


def extract_claude_transcript(paths, target_bytes=1_000_000):
    chunks = []
    total = 0
    for p in paths:
        chunks.append(f"\n=== CLAUDE SESSION: {Path(p).stem} ===\n")
        with open(p, "r", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                msg = obj.get("message")
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                content = msg.get("content")
                if role not in ("user", "assistant"):
                    continue
                parts = []
                if isinstance(content, str):
                    if content.strip():
                        parts.append(content.strip())
                elif isinstance(content, list):
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        t = item.get("type")
                        if t == "text" and item.get("text"):
                            parts.append(item["text"].strip())
                        elif t == "thinking" and item.get("thinking"):
                            parts.append(f"<thinking>\n{item['thinking'].strip()}\n</thinking>")
                        elif t == "tool_use":
                            name = item.get("name", "tool")
                            inp = json.dumps(item.get("input", {}), ensure_ascii=False)
                            parts.append(f"[tool_use: {name}] {inp}")
                        elif t == "tool_result":
                            res = item.get("content", "")
                            if isinstance(res, list):
                                res = "\n".join(
                                    x.get("text", "") for x in res if isinstance(x, dict) and x.get("type") == "text"
                                )
                            if isinstance(res, str) and res.strip():
                                parts.append(f"[tool_result]\n{res.strip()}")
                if parts:
                    block = f"\n## {role}\n" + "\n".join(parts) + "\n"
                    b = len(block.encode("utf-8"))
                    if total + b > target_bytes and total > 0:
                        return "".join(chunks)
                    chunks.append(block)
                    total += b
    return "".join(chunks)


def extract_agy_transcript(paths, target_bytes=1_000_000):
    chunks = []
    total = 0
    for p in paths:
        sess_id = Path(p).parents[2].name
        chunks.append(f"\n=== ANTIGRAVITY SESSION: {sess_id} ===\n")
        with open(p, "r", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                t = obj.get("type", "")
                parts = []
                if t == "USER_INPUT" and obj.get("content"):
                    parts.append(f"## user\n{obj['content'].strip()}")
                elif t == "PLANNER_RESPONSE":
                    if obj.get("thinking"):
                        parts.append(f"## assistant_thinking\n{obj['thinking'].strip()}")
                    if obj.get("response"):
                        parts.append(f"## assistant\n{obj['response'].strip()}")
                    if obj.get("tool_calls"):
                        parts.append(f"[tool_calls] {json.dumps(obj['tool_calls'], ensure_ascii=False)}")
                elif t == "GENERIC":
                    for k in ("command", "output", "content", "result", "response", "text"):
                        v = obj.get(k)
                        if isinstance(v, str) and v.strip():
                            parts.append(f"[{k}]\n{v.strip()}")
                if parts:
                    block = "\n" + "\n".join(parts) + "\n"
                    b = len(block.encode("utf-8"))
                    if total + b > target_bytes and total > 0:
                        return "".join(chunks)
                    chunks.append(block)
                    total += b
    return "".join(chunks)


def extract_codex_transcript(paths, target_bytes=1_000_000):
    chunks = []
    total = 0
    for p in paths:
        chunks.append(f"\n=== CODEX SESSION: {Path(p).stem} ===\n")
        with open(p, "r", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                t = obj.get("type")
                payload = obj.get("payload")
                if not isinstance(payload, dict):
                    continue
                parts = []
                if t == "response_item":
                    pt = payload.get("type")
                    if pt == "message":
                        role = payload.get("role", "unknown")
                        content = payload.get("content", [])
                        texts = []
                        if isinstance(content, list):
                            for c in content:
                                if isinstance(c, dict):
                                    txt = c.get("text") or c.get("input_text") or c.get("output_text")
                                    if txt:
                                        texts.append(txt.strip())
                        elif isinstance(content, str):
                            texts.append(content.strip())
                        if texts:
                            parts.append(f"## {role}\n" + "\n".join(texts))
                    elif pt == "reasoning":
                        summary = payload.get("summary")
                        if isinstance(summary, list):
                            st = [s.get("text", "") for s in summary if isinstance(s, dict) and s.get("text")]
                            if st:
                                parts.append("## reasoning\n" + "\n".join(st))
                    elif pt == "function_call":
                        parts.append(f"[tool_call: {payload.get('name','')}] {payload.get('arguments','')}")
                    elif pt == "function_call_output":
                        out = payload.get("output", "")
                        if isinstance(out, str) and out.strip():
                            parts.append(f"[tool_output]\n{out.strip()}")
                if parts:
                    block = "\n" + "\n".join(parts) + "\n"
                    b = len(block.encode("utf-8"))
                    if total + b > target_bytes and total > 0:
                        return "".join(chunks)
                    chunks.append(block)
                    total += b
    return "".join(chunks)


def classical_baselines(path: Path):
    raw_bytes = path.stat().st_size
    results = {"raw_bytes": raw_bytes}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # gzip -9
        gz_out = subprocess.check_output(["gzip", "-9", "-c", str(path)])
        results["gzip_9_bytes"] = len(gz_out)
        results["gzip_9_bpb"] = (len(gz_out) * 8.0) / raw_bytes

        # zstd -19
        zst_out = subprocess.check_output(["zstd", "-19", "-c", "-q", str(path)])
        results["zstd_19_bytes"] = len(zst_out)
        results["zstd_19_bpb"] = (len(zst_out) * 8.0) / raw_bytes

        # xz -9
        xz_out = subprocess.check_output(["xz", "-9", "-c", str(path)])
        results["xz_9_bytes"] = len(xz_out)
        results["xz_9_bpb"] = (len(xz_out) * 8.0) / raw_bytes
    return results


def main():
    datasets = {}

    # 1. Calibration: Magnifica humanitas
    p_mag = extract_magnifica()
    datasets["magnifica_humanitas"] = {
        "path": str(p_mag),
        "category": "calibration",
        "description": "Pope Leo XIV encyclical (paper calibration check)",
    }

    # 2. Claude raw JSONL (complete ~1MB coding session; pass via env or place in data/sources/)
    claude_raw_src = os.environ.get("CLAUDE_RAW_SRC", "data/sources/claude_session.jsonl")
    p_claude_raw = DATA_DIR / "claude_raw.jsonl"
    shutil.copyfile(claude_raw_src, p_claude_raw)
    datasets["claude_raw_jsonl"] = {
        "path": str(p_claude_raw),
        "category": "raw_jsonl",
        "description": "Complete Claude Code session JSONL as stored on disk",
    }

    # 3. Claude extracted transcript (~1MB across recent sessions)
    claude_sources = sorted(glob.glob(os.environ.get("CLAUDE_SOURCES_GLOB", "data/sources/claude_*.jsonl")))
    p_claude_txt = DATA_DIR / "claude_transcript.txt"
    p_claude_txt.write_bytes(extract_claude_transcript(claude_sources, 1_000_000).encode("utf-8"))
    datasets["claude_transcript"] = {
        "path": str(p_claude_txt),
        "category": "extracted_transcript",
        "description": "Extracted Claude Code dialogue + tool logs (no JSON envelope / crypto sigs)",
    }

    # 4. Antigravity raw JSONL (complete ~1.25MB session, no encrypted blobs)
    agy_raw_src = os.environ.get("AGY_RAW_SRC", "data/sources/agy_session.jsonl")
    p_agy_raw = DATA_DIR / "agy_raw.jsonl"
    shutil.copyfile(agy_raw_src, p_agy_raw)
    datasets["agy_raw_jsonl"] = {
        "path": str(p_agy_raw),
        "category": "raw_jsonl",
        "description": "Complete Antigravity transcript.jsonl as stored on disk",
    }

    # 5. Antigravity extracted transcript (~1MB across recent sessions)
    agy_sources = sorted(glob.glob(os.environ.get("AGY_SOURCES_GLOB", "data/sources/agy_*.jsonl")))
    p_agy_txt = DATA_DIR / "agy_transcript.txt"
    p_agy_txt.write_bytes(extract_agy_transcript(agy_sources, 1_000_000).encode("utf-8"))
    datasets["agy_transcript"] = {
        "path": str(p_agy_txt),
        "category": "extracted_transcript",
        "description": "Extracted Antigravity dialogue + thinking + tool logs",
    }

    # 6. Codex raw JSONL (complete ~983KB session)
    codex_raw_src = os.environ.get("CODEX_RAW_SRC", "data/sources/codex_session.jsonl")
    p_codex_raw = DATA_DIR / "codex_raw.jsonl"
    shutil.copyfile(codex_raw_src, p_codex_raw)
    datasets["codex_raw_jsonl"] = {
        "path": str(p_codex_raw),
        "category": "raw_jsonl",
        "description": "Complete Codex rollout JSONL as stored on disk",
    }

    # 7. Codex extracted transcript (~1MB across recent sessions)
    codex_sources = sorted(glob.glob(os.environ.get("CODEX_SOURCES_GLOB", "data/sources/codex_*.jsonl")))
    p_codex_txt = DATA_DIR / "codex_transcript.txt"
    p_codex_txt.write_bytes(extract_codex_transcript(codex_sources, 1_000_000).encode("utf-8"))
    datasets["codex_transcript"] = {
        "path": str(p_codex_txt),
        "category": "extracted_transcript",
        "description": "Extracted Codex dialogue + reasoning summaries + tool logs (no encrypted blobs)",
    }

    print(f"{'Dataset':<22} {'Size(KB)':>9} {'gzip-9':>8} {'zstd-19':>8} {'xz-9':>8}")
    print("-" * 60)
    for name, meta in datasets.items():
        stats = classical_baselines(Path(meta["path"]))
        meta.update(stats)
        print(
            f"{name:<22} {stats['raw_bytes']/1024:>9.1f} "
            f"{stats['gzip_9_bpb']:>8.4f} {stats['zstd_19_bpb']:>8.4f} {stats['xz_9_bpb']:>8.4f}"
        )

    out_json = RESULTS_DIR / "datasets_and_baselines.json"
    out_json.write_text(json.dumps(datasets, indent=2))
    print(f"\nSaved metadata and baselines to {out_json}")


if __name__ == "__main__":
    main()
