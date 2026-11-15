#!/usr/bin/env python3
"""Validate Jaume Omni trainable checkpoints on a feature manifest."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = "/home/developer/.cache/modelscope/models/LightNeko--Jaume/snapshots/master/code/repo"
sys.path.insert(0, REPO)

from jaume.device import resolve_device, describe
from jaume.omni.config import OmniConfig
from jaume.omni.data import OmniFeatureDataset, collate_omni
from jaume.omni.model import JaumeOmniModel


def load_checkpoint(model, path):
    state = torch.load(os.path.join(path, "omni_trainable.pt"),
                       map_location="cpu", weights_only=True)
    current = {n: p for n, p in model.named_parameters() if p.requires_grad}
    saved = state["trainable"]
    missing = sorted(set(current) - set(saved))
    unexpected = sorted(set(saved) - set(current))
    if missing or unexpected:
        raise RuntimeError(f"mismatch missing={missing[:5]} unexpected={unexpected[:5]}")
    with torch.no_grad():
        for n, t in saved.items():
            current[n].copy_(t.to(current[n].device))
    return state



def _speaker_vocab(manifest_paths):
    import json
    spk = set()
    for p in manifest_paths:
        if not p:
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("speaker"):
                        spk.add(r["speaker"])
    return {s: i for i, s in enumerate(sorted(spk))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="npu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = OmniConfig.from_dict(json.load(f))
    device = resolve_device(args.device)
    tok = AutoTokenizer.from_pretrained(cfg.thinker_path, trust_remote_code=True)
    speaker_to_id = _speaker_vocab([args.manifest])
    if speaker_to_id and cfg.speaker_num == 0:
        cfg.speaker_num = len(speaker_to_id)
    ds = OmniFeatureDataset(args.manifest, tok, 128, cfg.audio_hidden_size,
                            cfg.codec_num_codebooks, speaker_to_id=speaker_to_id)
    model = JaumeOmniModel(cfg, load_thinker=True).to(device)
    state = load_checkpoint(model, args.checkpoint)
    model.eval()
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0,
                        collate_fn=lambda b: collate_omni(b, audio_dim=cfg.audio_hidden_size))
    total = 0.0
    text_sum = 0.0
    audio_sum = 0.0
    n = 0
    t0 = time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["input_ids"].clone()
            labels[~batch["text_mask"]] = -100
            attn = batch["text_mask"].long()
            loss, parts = model(
                input_ids=batch["input_ids"],
                audio_features=batch["audio_features"],
                attention_mask=attn,
                audio_input_mask=batch["audio_input_mask"],
                text_labels=labels,
                text_segment_len=batch["input_ids"].shape[1],
                audio_codes=batch["audio_codes"],
                audio_codes_mask=batch["audio_codes_mask"],
                speaker_ids=batch.get("speaker_ids"),
            )
            total += float(loss)
            text_sum += float(parts["text"])
            audio_sum += float(parts["audio"])
            n += 1
    result = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "step": int(state.get("step", -1)),
        "samples": len(ds),
        "batches": n,
        "loss": total / max(n, 1),
        "text": text_sum / max(n, 1),
        "audio": audio_sum / max(n, 1),
        "seconds": time.time() - t0,
        "device": str(device),
    }
    print(json.dumps(result, ensure_ascii=False))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()