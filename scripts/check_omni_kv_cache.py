#!/usr/bin/env python3
"""Parity and latency check for the Jaume-omni Talker KV cache."""
from __future__ import annotations

import argparse
import time

import torch

from jaume.device import resolve_device
from jaume.omni.config import OmniConfig
from jaume.omni.model import JaumeOmniModel


def make_model(device: str) -> JaumeOmniModel:
    cfg = OmniConfig(
        thinker_path="", thinker_hidden_size=64, thinker_num_layers=2,
        bridge_layer=1, audio_hidden_size=16, audio_projector_hidden=32,
        codec_num_codebooks=4, codec_codebook_size=32,
        talker_hidden_size=64, talker_num_layers=2, talker_num_heads=4,
        bridge_hidden_size=64, speaker_num=3, speaker_embedding_dim=16,
    )
    return JaumeOmniModel(cfg, load_thinker=False).to(device).eval()


def parity(model: JaumeOmniModel, device: str) -> float:
    torch.manual_seed(0)
    x = torch.randn(2, 12, model.config.talker_hidden_size, device=device)
    t = x.shape[1]
    mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=device), 1)
    with torch.no_grad():
        full = model.talker(x, mask=mask)
        caches, parts = [], []
        for i in range(t):
            parts.append(model._talker_forward_cached(x[:, i:i + 1], caches))
        inc = torch.cat(parts, dim=1)
    return (full - inc).abs().max().item()


def bench(model: JaumeOmniModel, device: str, frames: int, cached: bool) -> float:
    x = torch.randn(1, model.config.talker_hidden_size, device=device)
    caches = []
    seq = model.codec_start.expand(1, -1, -1).to(x.dtype)
    if device.startswith("npu"):
        torch.npu.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for step in range(frames):
            if cached:
                h = model._talker_forward_cached(seq[:, -1:] if step else seq, caches)
            else:
                t = seq.shape[1]
                mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=device), 1)
                h = model.talker(seq, mask=mask)
            _ = model.codebook_head(h[:, -1:, :])
            seq = torch.cat([seq, x[:, None, :]], dim=1)
    if device.startswith("npu"):
        torch.npu.synchronize()
    return time.perf_counter() - start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="npu")
    ap.add_argument("--frames", type=int, nargs="+", default=[64, 256])
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()
    device = resolve_device(args.device)
    model = make_model(device)
    diff = parity(model, device)
    print(f"[kv] device={device} parity_max_abs_diff={diff:.3e}")
    # Half precision (bf16/fp16) accumulates a little more error than fp32.
    if diff > 5e-3:
        raise SystemExit("KV cache parity failed")
    for n in args.frames:
        old = bench(model, device, n, cached=False)
        new = bench(model, device, n, cached=True)
        print(f"[kv] frames={n:4d} full={old:8.2f}s cached={new:8.2f}s speedup={old/new:5.2f}x")


if __name__ == "__main__":
    main()
