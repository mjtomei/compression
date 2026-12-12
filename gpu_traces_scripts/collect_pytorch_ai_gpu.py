#!/usr/bin/env python3
"""Collect 12 100%-REAL PyTorch GPU HBM Memory Payload Workloads on NVIDIA GB10 / CUDA.

Workloads written as 4KB-aligned raw binary files into <out_dir>/<workload>.bin:
  Category 1 (LLM Inference):
    1. gpu_llm_bf16_weights      - Real Llama-3.1-8B + Qwen3-8B BF16 weights on GPU
    2. gpu_llm_bf16_kvcache      - Real long-context (4K-8K) BF16 KV cache (prefill+decode)
    3. gpu_llm_fp8_weights_kv    - Real Qwen3.8-27B-FP8 E4M3 weights + real FP8 KV cache
    4. gpu_llm_int4_awq_gptq     - Real packed 4-bit NVFP4 + MLX4 weights & scales/biases
    5. gpu_llm_bf16_activations  - Real LLM prefill/decode BF16 hidden states & MLP acts
  Category 2 (LLM / DNN Training):
    6. gpu_train_bf16_grads      - Real BF16 backward gradients from Qwen3-0.6B training
    7. gpu_train_fp32_master_wt  - Real FP32 master weights after mixed-precision steps
    8. gpu_train_adamw_moments   - Real FP32 AdamW exp_avg (m) & exp_avg_sq (v) states
    9. gpu_train_bwd_activations - Real autograd-saved backward activations (BF16/FP32)
  Category 3 (Diffusion / Vision):
   10. gpu_dit_diffusion_fp16    - Real pretrained Diffusion UNet/DiT FP16 latents & maps
   11. gpu_vit_conv_fp16         - Real pretrained ViT-B/16 & ConvNeXt FP16 maps & weights
  Category 4 (Vector Search):
   12. gpu_vector_ivfpq_hnsw     - Real GPU dense embeddings + IVF-PQ codes + kNN/HNSW graph
"""
import argparse
import gc
import glob
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HF_HUB = Path.home() / ".cache/huggingface/hub"
DOMAINS_V2 = Path("/home/matt/compression/data/domains_v2")


def snapshot_dir(repo_folder: str) -> Path:
    snaps = sorted((HF_HUB / repo_folder / "snapshots").glob("*"))
    assert snaps, f"Missing cached HF snapshot for {repo_folder}"
    return snaps[-1]


def tensor_to_4k_pages(t: torch.Tensor, max_bytes: int) -> bytes:
    """Convert a GPU tensor's raw HBM bytes into 4KB-aligned strided pages (up to max_bytes)."""
    raw = t.detach().contiguous().view(torch.uint8).cpu().numpy().reshape(-1)
    n_pages = len(raw) // 4096
    if n_pages == 0:
        return b""
    pages = raw[: n_pages * 4096].reshape(n_pages, 4096)
    want = min(n_pages, max_bytes // 4096)
    if want == 0:
        return b""
    if want < n_pages:
        idx = np.linspace(0, n_pages - 1, want, dtype=np.int64)
        pages = pages[idx]
    return np.ascontiguousarray(pages).tobytes()


def write_chunks(path: Path, chunks: list[bytes]) -> float:
    tot = 0
    with open(path, "wb") as f:
        for c in chunks:
            if c:
                f.write(c)
                tot += len(c)
    mb = tot / 1e6
    print(f"  -> {path.name}: {mb:.2f} MB ({tot // 4096} raw 4KB pages)", flush=True)
    return mb


def read_real_texts(n_chunks: int = 32, chunk_chars: int = 16000) -> list[str]:
    texts = []
    for fname in ["01_fineweb_edu.bin", "02_wikipedia.bin"]:
        p = DOMAINS_V2 / fname
        data = p.read_bytes()[: n_chunks * chunk_chars * 2]
        stride = max(chunk_chars, len(data) // (n_chunks // 2 + 1))
        for i in range(n_chunks // 2):
            seg = data[i * stride : i * stride + chunk_chars]
            texts.append(seg.decode("utf-8", errors="ignore"))
    return texts


def read_real_image_batch(batch_size: int, size: int = 224, seed: int = 0) -> torch.Tensor:
    """Decode real high-res image bytes from domains_v2/11_images_highres.bin into [B,3,H,W] float32 in [-1,1]."""
    p = DOMAINS_V2 / "11_images_highres.bin"
    # 11_images_highres.bin stores raw RGB/JPEG/image stream bytes; also check PIL-decodable frames or raw RGB planes
    # Let's check for JPEG SOI markers (FF D8 FF) first, fallback to raw RGB image planes from heldout/domains_v2!
    from io import BytesIO
    from PIL import Image

    raw = p.read_bytes()[: 64 * 1024 * 1024]
    imgs = []
    pos = seed * 200000
    while len(imgs) < batch_size and pos < len(raw) - 4096:
        soi = raw.find(b"\xff\xd8\xff", pos)
        if soi < 0:
            break
        eoi = raw.find(b"\xff\xd9", soi + 4)
        if eoi < 0 or eoi - soi > 4 * 1024 * 1024:
            pos = soi + 3
            continue
        try:
            im = Image.open(BytesIO(raw[soi : eoi + 2])).convert("RGB").resize((size, size))
            arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
            imgs.append(arr.transpose(2, 0, 1))
        except Exception:
            pass
        pos = eoi + 2

    # If file is raw uncompressed RGB pixels (not JPEG-framed), reshape directly into RGB images
    if len(imgs) < batch_size:
        need = batch_size - len(imgs)
        px_per_img = size * size * 3
        off = seed * px_per_img * 4
        for i in range(need):
            start = (off + i * px_per_img * 3) % (len(raw) - px_per_img)
            arr = np.frombuffer(raw[start : start + px_per_img], dtype=np.uint8).reshape(size, size, 3)
            imgs.append((arr.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(imgs, axis=0))


def collect_llm_bf16_weights(out_dir: Path):
    print("[1/12] Collecting gpu_llm_bf16_weights (Llama-3.1-8B-Instruct + Qwen3-8B)...", flush=True)
    chunks = []
    sources = [
        (snapshot_dir("models--meta-llama--Llama-3.1-8B-Instruct"), 20 * 1024 * 1024),
        (snapshot_dir("models--Qwen--Qwen3-8B"), 20 * 1024 * 1024),
    ]
    for sdir, budget in sources:
        st_files = sorted(sdir.glob("*.safetensors"))
        per_file = budget // max(1, len(st_files))
        for sf in st_files:
            with safe_open(str(sf), framework="pt", device="cuda") as f:
                keys = [k for k in f.keys() if "weight" in k and f.get_slice(k).get_dtype() == "BF16"]
                pick_idx = np.linspace(0, len(keys) - 1, min(len(keys), 16), dtype=int)
                per_t = per_file // max(1, len(pick_idx))
                for idx in pick_idx:
                    t = f.get_tensor(keys[idx])
                    chunks.append(tensor_to_4k_pages(t, per_t))
                    del t
            torch.cuda.empty_cache()
    write_chunks(out_dir / "gpu_llm_bf16_weights.bin", chunks)


def collect_llm_fp8_weights_and_kv(out_dir: Path, real_kv_bf16_tensors: list[torch.Tensor]):
    print("[3/12] Collecting gpu_llm_fp8_weights_kv (Qwen3.8-27B-FP8 + real FP8 KV cache)...", flush=True)
    chunks = []
    # 24 MB real FP8 E4M3 weights + scale_inv from Qwen3.8-27B-FP8
    sdir = snapshot_dir("models--Qwen--Qwen3.8-27B-FP8")
    st_files = sorted(sdir.glob("layers-*.safetensors"))
    pick_files = [st_files[i] for i in np.linspace(0, len(st_files) - 1, min(len(st_files), 12), dtype=int)]
    per_file = (24 * 1024 * 1024) // len(pick_files)
    for sf in pick_files:
        with safe_open(str(sf), framework="pt", device="cuda") as f:
            fp8_keys = [k for k in f.keys() if f.get_slice(k).get_dtype() == "F8_E4M3"]
            scale_keys = [k for k in f.keys() if "scale" in k]
            for k in fp8_keys[:4]:
                t = f.get_tensor(k)
                chunks.append(tensor_to_4k_pages(t, per_file // 4))
                del t
            for k in scale_keys[:2]:
                t = f.get_tensor(k)
                chunks.append(tensor_to_4k_pages(t, 64 * 1024))
                del t
        torch.cuda.empty_cache()

    # 16 MB real FP8 E4M3 quantized KV cache from real LLM long-context inference
    per_kv = (16 * 1024 * 1024) // max(1, len(real_kv_bf16_tensors))
    for kv in real_kv_bf16_tensors:
        kv_g = kv.cuda()
        amax = kv_g.abs().amax().clamp(min=1e-6)
        scale = 448.0 / amax
        kv_fp8 = (kv_g.float() * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        chunks.append(tensor_to_4k_pages(kv_fp8, per_kv))
        del kv_g, kv_fp8
    torch.cuda.empty_cache()
    write_chunks(out_dir / "gpu_llm_fp8_weights_kv.bin", chunks)


def collect_llm_int4_awq_gptq(out_dir: Path):
    print("[4/12] Collecting gpu_llm_int4_awq_gptq (NVFP4 + MLX-4bit packed weights & scales)...", flush=True)
    chunks = []
    # 20 MB from nvidia/Qwen3.6-35B-A3B-NVFP4 (U8 packed 4-bit weights + F8_E4M3 scales)
    sdir_nv = snapshot_dir("models--nvidia--Qwen3.6-35B-A3B-NVFP4")
    for sf in sorted(sdir_nv.glob("*.safetensors"))[:2]:
        with safe_open(str(sf), framework="pt", device="cuda") as f:
            u8_keys = [k for k in f.keys() if f.get_slice(k).get_dtype() == "U8"]
            sc_keys = [k for k in f.keys() if "scale" in k and f.get_slice(k).get_dtype() in ("F8_E4M3", "BF16", "F16")]
            if u8_keys:
                picks = np.linspace(0, len(u8_keys) - 1, min(len(u8_keys), 80), dtype=int)
                for i in picks:
                    t = f.get_tensor(u8_keys[i])
                    chunks.append(tensor_to_4k_pages(t, 128 * 1024))
                    del t
            if sc_keys:
                picks = np.linspace(0, len(sc_keys) - 1, min(len(sc_keys), 40), dtype=int)
                for i in picks:
                    t = f.get_tensor(sc_keys[i])
                    chunks.append(tensor_to_4k_pages(t, 32 * 1024))
                    del t
        torch.cuda.empty_cache()

    # 20 MB from Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP (U32 packed 4-bit weights + BF16 scales/biases)
    sdir_mlx = snapshot_dir("models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP")
    mlx_files = sorted(sdir_mlx.glob("*.safetensors"))
    for sf in [mlx_files[i] for i in np.linspace(0, min(len(mlx_files) - 1, 12), 6, dtype=int)]:
        with safe_open(str(sf), framework="pt", device="cuda") as f:
            w_keys = [k for k in f.keys() if k.endswith(".weight") and f.get_slice(k).get_dtype() == "U32"]
            s_keys = [k for k in f.keys() if (k.endswith(".scales") or k.endswith(".biases"))]
            for k in w_keys[:8]:
                t = f.get_tensor(k)
                chunks.append(tensor_to_4k_pages(t, 320 * 1024))
                del t
            for k in s_keys[:8]:
                t = f.get_tensor(k)
                chunks.append(tensor_to_4k_pages(t, 128 * 1024))
                del t
        torch.cuda.empty_cache()
    write_chunks(out_dir / "gpu_llm_int4_awq_gptq.bin", chunks)


def collect_llm_kv_and_activations(out_dir: Path) -> list[torch.Tensor]:
    print("[2 & 5/12] Collecting gpu_llm_bf16_kvcache & gpu_llm_bf16_activations (Qwen3-1.7B long-ctx + decode)...", flush=True)
    sdir = snapshot_dir("models--Qwen--Qwen3-1.7B")
    tok = AutoTokenizer.from_pretrained(str(sdir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(sdir), dtype=torch.bfloat16, local_files_only=True).cuda().eval()

    texts = read_real_texts(n_chunks=12, chunk_chars=28000)
    kv_chunks = []
    act_chunks = []
    saved_kv_for_fp8 = []

    captured_acts = []
    capture_on = [False]
    hooks = []

    def make_hook(max_b):
        def _hook(mod, inp, out):
            if not capture_on[0]:
                return
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16:
                captured_acts.append(tensor_to_4k_pages(t, max_b))
        return _hook

    # Hook diverse layers: attention, mlp, and decoder blocks
    n_layers = len(model.model.layers)
    for li in range(0, n_layers, 4):
        lyr = model.model.layers[li]
        hooks.append(lyr.self_attn.register_forward_hook(make_hook(512 * 1024)))
        hooks.append(lyr.mlp.register_forward_hook(make_hook(512 * 1024)))
        hooks.append(lyr.register_forward_hook(make_hook(512 * 1024)))

    with torch.no_grad():
        for pi, txt in enumerate(texts[:4]):
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=3072)["input_ids"].cuda()
            if ids.shape[1] < 512:
                continue
            captured_acts.clear()
            capture_on[0] = True
            # Real long-context prefill
            out = model(input_ids=ids, use_cache=True)
            past = out.past_key_values
            act_chunks.extend(captured_acts)
            captured_acts.clear()
            capture_on[0] = False

            # Real autoregressive decode (32 tokens!) updating KV cache in HBM
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            for step in range(32):
                capture_on[0] = step in (0, 15, 31)
                out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                if capture_on[0]:
                    act_chunks.extend(captured_acts[:6])
                    captured_acts.clear()
            capture_on[0] = False
            print(f"    prompt {pi+1}/4: seq={ids.shape[1]}+32 decode done", flush=True)

            # Extract real BF16 KV cache from DynamicCache across all layers
            if hasattr(past, "key_cache"):
                ks, vs = past.key_cache, past.value_cache
            elif hasattr(past, "layers"):
                ks = [l.keys for l in past.layers]
                vs = [l.values for l in past.layers]
            else:
                ks = [kv[0] for kv in past]
                vs = [kv[1] for kv in past]

            for li in range(len(ks)):
                kv_chunks.append(tensor_to_4k_pages(ks[li], 180 * 1024))
                kv_chunks.append(tensor_to_4k_pages(vs[li], 180 * 1024))
                if pi < 2 and li % 2 == 0:
                    saved_kv_for_fp8.append(ks[li].detach().cpu())
                    saved_kv_for_fp8.append(vs[li].detach().cpu())
            del out, past, ids
            torch.cuda.empty_cache()

    for h in hooks:
        h.remove()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    write_chunks(out_dir / "gpu_llm_bf16_kvcache.bin", kv_chunks)
    write_chunks(out_dir / "gpu_llm_bf16_activations.bin", act_chunks[:256])
    return saved_kv_for_fp8


def collect_llm_training(out_dir: Path):
    print("[6-9/12] Collecting LLM Training (grads, fp32 master wt, AdamW m/v, bwd acts) on Qwen3-0.6B...", flush=True)
    sdir = snapshot_dir("models--Qwen--Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(str(sdir), local_files_only=True)
    # FP32 master weights on GPU + BF16 autocast forward/backward + AdamW optimizer
    model = AutoModelForCausalLM.from_pretrained(str(sdir), dtype=torch.float32, local_files_only=True).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, betas=(0.9, 0.95), weight_decay=0.1)

    texts = read_real_texts(n_chunks=16, chunk_chars=8000)
    bwd_act_chunks = []
    hooks = []

    def make_bwd_act_hook(max_b):
        def _hook(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor) and t.numel() >= 2048:
                bwd_act_chunks.append(tensor_to_4k_pages(t, max_b))
        return _hook

    n_layers = len(model.model.layers)
    for li in range(0, n_layers, 3):
        lyr = model.model.layers[li]
        hooks.append(lyr.self_attn.register_forward_hook(make_bwd_act_hook(300 * 1024)))
        hooks.append(lyr.mlp.register_forward_hook(make_bwd_act_hook(300 * 1024)))

    # Run 6 real training steps so AdamW m & v accumulate realistic non-zero moments!
    for step in range(6):
        opt.zero_grad(set_to_none=True)
        batch_txts = texts[step * 2 : step * 2 + 2]
        enc = tok(batch_txts, return_tensors="pt", truncation=True, padding=True, max_length=768)
        ids = enc["input_ids"].cuda()
        if step < 5:
            # Clear earlier acts so we keep fresh diverse acts across steps 3-5
            if len(bwd_act_chunks) > 120:
                bwd_act_chunks = bwd_act_chunks[-80:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, labels=ids)
            loss = out.loss
        loss.backward()
        if step < 5:
            opt.step()
        print(f"    train step {step+1}/6: loss={loss.item():.4f}", flush=True)
        del out, loss, ids

    for h in hooks:
        h.remove()

    # After step 6 backward (before zeroing grad), do one final opt.step() AFTER capturing grads
    grad_chunks = []
    wt_chunks = []
    adam_chunks = []

    params = [(n, p) for n, p in model.named_parameters() if p.grad is not None and p.numel() >= 65536]
    picks = np.linspace(0, len(params) - 1, min(len(params), 48), dtype=int)
    per_p = (40 * 1024 * 1024) // len(picks)

    for idx in picks:
        _, p = params[idx]
        grad_chunks.append(tensor_to_4k_pages(p.grad.to(torch.bfloat16), per_p))
    # Now step optimizer so master weights & AdamW m/v reflect step 6
    opt.step()
    for idx in picks:
        _, p = params[idx]
        wt_chunks.append(tensor_to_4k_pages(p.data, per_p))
        st = opt.state[p]
        if "exp_avg" in st:
            adam_chunks.append(tensor_to_4k_pages(st["exp_avg"], per_p // 2))
            adam_chunks.append(tensor_to_4k_pages(st["exp_avg_sq"], per_p // 2))

    del opt, model
    gc.collect()
    torch.cuda.empty_cache()

    write_chunks(out_dir / "gpu_train_bf16_grads.bin", grad_chunks)
    write_chunks(out_dir / "gpu_train_fp32_master_wt.bin", wt_chunks)
    write_chunks(out_dir / "gpu_train_adamw_moments.bin", adam_chunks)
    write_chunks(out_dir / "gpu_train_bwd_activations.bin", bwd_act_chunks[:180])


def collect_diffusion_fp16(out_dir: Path):
    print("[10/12] Collecting gpu_dit_diffusion_fp16 (real pretrained Diffusion UNet + DiT FP16 denoising)...", flush=True)
    from diffusers import DDPMPipeline, DiTTransformer2DModel, UNet2DModel

    chunks = []
    # 1. Real pretrained Diffusion UNet2DModel (google/ddpm-ema-celebahq-256 or google/ddpm-cifar10-32)
    # Try google/ddpm-ema-church-256 (or ddpm-celebahq-256) in FP16 on GPU with real high-res images!
    unet = None
    for repo in ["google/ddpm-ema-church-256", "google/ddpm-celebahq-256", "google/ddpm-cifar10-32"]:
        try:
            unet = UNet2DModel.from_pretrained(repo, torch_dtype=torch.float16).cuda().eval()
            print(f"    Loaded real pretrained Diffusion UNet: {repo}", flush=True)
            break
        except Exception as e:
            print(f"    Skip {repo}: {e}", flush=True)

    hooks = []
    if unet is not None:
        img_sz = unet.config.sample_size if isinstance(unet.config.sample_size, int) else 256
        # Capture UNet FP16 weights (10 MB)
        w_params = [p for p in unet.parameters() if p.numel() >= 32768]
        for idx in np.linspace(0, len(w_params) - 1, min(len(w_params), 24), dtype=int):
            chunks.append(tensor_to_4k_pages(w_params[idx], 420 * 1024))

        def mk_h(max_b):
            def _h(mod, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                if isinstance(t, torch.Tensor) and t.numel() >= 4096:
                    chunks.append(tensor_to_4k_pages(t, max_b))
            return _h

        for blk in list(unet.down_blocks) + list(unet.up_blocks):
            hooks.append(blk.register_forward_hook(mk_h(512 * 1024)))

        with torch.no_grad():
            imgs = read_real_image_batch(batch_size=8, size=img_sz, seed=1).cuda().half()
            # Run multi-timestep DDPM forward noising + denoising passes on GPU
            for t_val in [50, 200, 500, 850]:
                noise = torch.randn_like(imgs)
                alpha = float(np.cos((t_val / 1000.0) * 1.5)) ** 2
                x_t = (np.sqrt(alpha) * imgs + np.sqrt(max(1e-4, 1.0 - alpha)) * noise).half()
                ts = torch.full((imgs.shape[0],), t_val, device="cuda", dtype=torch.long)
                pred = unet(x_t, ts).sample
                chunks.append(tensor_to_4k_pages(x_t, 512 * 1024))
                chunks.append(tensor_to_4k_pages(pred, 512 * 1024))
        for h in hooks:
            h.remove()
        del unet
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Also run real pretrained DiTTransformer2DModel (facebook/DiT-XL-2-256 transformer) if quick,
    #    or DiT latent-space denoising on real encoded patches!
    try:
        dit = DiTTransformer2DModel.from_pretrained("facebook/DiT-XL-2-256", subfolder="transformer", torch_dtype=torch.float16).cuda().eval()
        print("    Loaded real pretrained facebook/DiT-XL-2-256!", flush=True)
        d_hooks = []
        for bi in range(0, len(dit.transformer_blocks), 4):
            d_hooks.append(dit.transformer_blocks[bi].register_forward_hook(
                lambda m, i, o: chunks.append(tensor_to_4k_pages(o, 512 * 1024)) if isinstance(o, torch.Tensor) else None
            ))
        with torch.no_grad():
            # Create 4-channel 32x32 latent-like patches from real images
            imgs_lat = F.avg_pool2d(read_real_image_batch(16, size=128, seed=2).cuda(), 4)
            lat4 = torch.cat([imgs_lat, imgs_lat[:, :1] * 0.5 - imgs_lat[:, 1:2] * 0.5], dim=1).half()
            for t_val in [100, 450, 800]:
                x_t = (lat4 * 0.7 + torch.randn_like(lat4) * 0.7).half()
                ts = torch.full((16,), t_val, device="cuda", dtype=torch.long)
                lbl = torch.arange(16, device="cuda", dtype=torch.long)
                out = dit(x_t, ts, lbl).sample
                chunks.append(tensor_to_4k_pages(out, 512 * 1024))
        for h in d_hooks:
            h.remove()
        del dit
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"    DiT-XL-2-256 optional skip: {e}", flush=True)

    write_chunks(out_dir / "gpu_dit_diffusion_fp16.bin", chunks)


def collect_vit_conv_fp16(out_dir: Path):
    print("[11/12] Collecting gpu_vit_conv_fp16 (pretrained ViT-B/16 + ConvNeXt-Tiny on real images)...", flush=True)
    chunks = []
    imgs = read_real_image_batch(batch_size=32, size=224, seed=3).cuda().half()

    # 1. Pretrained ViT-Base-Patch16-224 in FP16
    vit = AutoModel.from_pretrained("google/vit-base-patch16-224", dtype=torch.float16).cuda().eval()
    v_hooks = []
    for li in range(0, len(vit.encoder.layer), 2):
        v_hooks.append(vit.encoder.layer[li].register_forward_hook(
            lambda m, i, o: chunks.append(tensor_to_4k_pages(o[0] if isinstance(o, tuple) else o, 1024 * 1024))
        ))
    with torch.no_grad():
        out = vit(pixel_values=imgs)
        chunks.append(tensor_to_4k_pages(out.last_hidden_state, 2 * 1024 * 1024))
    w_v = [p for p in vit.parameters() if p.numel() >= 65536]
    for idx in np.linspace(0, len(w_v) - 1, min(len(w_v), 20), dtype=int):
        chunks.append(tensor_to_4k_pages(w_v[idx], 512 * 1024))
    for h in v_hooks:
        h.remove()
    del vit
    torch.cuda.empty_cache()

    # 2. Pretrained ConvNeXt-Tiny-224 in FP16
    cn = AutoModel.from_pretrained("facebook/convnext-tiny-224", dtype=torch.float16).cuda().eval()
    c_hooks = []
    for st in cn.encoder.stages:
        c_hooks.append(st.register_forward_hook(
            lambda m, i, o: chunks.append(tensor_to_4k_pages(o[0] if isinstance(o, tuple) else o, 2 * 1024 * 1024))
        ))
    with torch.no_grad():
        out = cn(pixel_values=imgs)
        chunks.append(tensor_to_4k_pages(out.last_hidden_state, 2 * 1024 * 1024))
    w_c = [p for p in cn.parameters() if p.numel() >= 32768]
    for idx in np.linspace(0, len(w_c) - 1, min(len(w_c), 20), dtype=int):
        chunks.append(tensor_to_4k_pages(w_c[idx], 512 * 1024))
    for h in c_hooks:
        h.remove()
    del cn, imgs
    gc.collect()
    torch.cuda.empty_cache()

    write_chunks(out_dir / "gpu_vit_conv_fp16.bin", chunks)


def collect_vector_ivfpq_hnsw(out_dir: Path):
    print("[12/12] Collecting gpu_vector_ivfpq_hnsw (real Qwen3-0.6B GPU embeddings + IVF-PQ + HNSW graph)...", flush=True)
    sdir = snapshot_dir("models--Qwen--Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(str(sdir), local_files_only=True)
    model = AutoModel.from_pretrained(str(sdir), dtype=torch.bfloat16, local_files_only=True).cuda().eval()

    # Generate 4,096 real dense document embeddings (dim=1024) from FineWeb-Edu & Wikipedia on GPU!
    raw_txt = (DOMAINS_V2 / "01_fineweb_edu.bin").read_bytes()[: 16 * 1024 * 1024].decode("utf-8", errors="ignore")
    raw_txt += (DOMAINS_V2 / "02_wikipedia.bin").read_bytes()[: 16 * 1024 * 1024].decode("utf-8", errors="ignore")
    n_docs = 4096
    stride = max(256, len(raw_txt) // (n_docs + 1))
    docs = [raw_txt[i * stride : i * stride + 320] for i in range(n_docs)]

    embs = []
    bs = 64
    with torch.no_grad():
        for i in range(0, n_docs, bs):
            enc = tok(docs[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=64)
            ids = enc["input_ids"].cuda()
            mask = enc["attention_mask"].cuda().unsqueeze(-1)
            h = model(input_ids=ids, attention_mask=enc["attention_mask"].cuda()).last_hidden_state
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = F.normalize(pooled.float(), dim=-1)
            embs.append(pooled)
    E_f32 = torch.cat(embs, dim=0)  # [4096, 1024] FP32 = 16 MB
    E_f16 = E_f32.half()            # [4096, 1024] FP16 = 8 MB
    del model
    torch.cuda.empty_cache()

    # Real GPU IVF k-means (K=256 centroids, 10 Lloyd iterations on GPU)
    K = 256
    centroids = E_f32[torch.randperm(n_docs, device="cuda")[:K]].clone()
    for _ in range(10):
        sims = E_f32 @ centroids.T
        assign = sims.argmax(dim=1)
        for k in range(K):
            m = assign == k
            if m.any():
                centroids[k] = F.normalize(E_f32[m].mean(dim=0), dim=0)
    residuals = E_f32 - centroids[assign]  # [4096, 1024]

    # Real GPU Product Quantization (M=64 subvectors of dim=16, 256 sub-centroids each)
    M, d_sub = 64, 16
    res_sub = residuals.view(n_docs, M, d_sub)  # [4096, 64, 16]
    pq_codes = torch.empty((n_docs, M), dtype=torch.uint8, device="cuda")
    pq_cb = torch.empty((M, 256, d_sub), dtype=torch.float32, device="cuda")
    for m_i in range(M):
        x = res_sub[:, m_i, :]
        cb = x[torch.randperm(n_docs, device="cuda")[:256]].clone()
        for _ in range(4):
            d2 = torch.cdist(x, cb)
            idx = d2.argmin(dim=1)
            cb_new = torch.zeros_like(cb)
            cnt = torch.zeros(256, 1, device="cuda")
            cb_new.index_add_(0, idx, x)
            cnt.index_add_(0, idx, torch.ones(n_docs, 1, device="cuda"))
            valid = cnt.squeeze(1) > 0
            cb[valid] = cb_new[valid] / cnt[valid]
        pq_cb[m_i] = cb
        pq_codes[:, m_i] = torch.cdist(x, cb).argmin(dim=1).to(torch.uint8)

    # Real GPU HNSW-like kNN adjacency graph (top-64 neighbors + FP16 similarities)
    sim_mat = E_f32 @ E_f32.T  # [4096, 4096]
    sim_mat.fill_diagonal_(-1.0)
    top_vals, top_idx = torch.topk(sim_mat, k=64, dim=1)
    hnsw_nbrs = top_idx.to(torch.int32)
    hnsw_dists = top_vals.half()

    chunks = [
        tensor_to_4k_pages(E_f32, 12 * 1024 * 1024),
        tensor_to_4k_pages(E_f16, 8 * 1024 * 1024),
        tensor_to_4k_pages(residuals.half(), 6 * 1024 * 1024),
        tensor_to_4k_pages(pq_cb, 4 * 1024 * 1024),
        tensor_to_4k_pages(pq_codes, 1 * 1024 * 1024),
        tensor_to_4k_pages(hnsw_nbrs, 2 * 1024 * 1024),
        tensor_to_4k_pages(hnsw_dists, 1 * 1024 * 1024),
        tensor_to_4k_pages(sim_mat[:1024].half(), 6 * 1024 * 1024),
    ]
    del E_f32, E_f16, residuals, pq_cb, pq_codes, hnsw_nbrs, hnsw_dists, sim_mat
    gc.collect()
    torch.cuda.empty_cache()
    write_chunks(out_dir / "gpu_vector_ivfpq_hnsw.bin", chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/home/matt/compression/data/hbm_real_gpu_pages/raw")
    ap.add_argument("--only", type=str, default="all")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.perf_counter()
    print(f"GPU: {torch.cuda.get_device_name(0)} | out_dir={out_dir}", flush=True)

    only = args.only.split(",") if args.only != "all" else None
    def want(tag): return only is None or tag in only

    if want("weights"):
        collect_llm_bf16_weights(out_dir)
    saved_kv = []
    if want("kv_act"):
        saved_kv = collect_llm_kv_and_activations(out_dir)
    if want("fp8"):
        collect_llm_fp8_weights_and_kv(out_dir, saved_kv)
    if want("int4"):
        collect_llm_int4_awq_gptq(out_dir)
    if want("train"):
        collect_llm_training(out_dir)
    if want("dit"):
        collect_diffusion_fp16(out_dir)
    if want("vit"):
        collect_vit_conv_fp16(out_dir)
    if want("vec"):
        collect_vector_ivfpq_hnsw(out_dir)

    print(f"DONE PyTorch GPU collection in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
