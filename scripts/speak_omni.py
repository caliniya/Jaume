#!/usr/bin/env python3
"""Generate speech with Jaume-omni.

The model predicts Mimi codes; this script decodes them back to 24 kHz wav.
It deliberately keeps ASR/audio preprocessing out of the NPU training process.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from transformers import AutoTokenizer, MimiModel

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from jaume.device import resolve_device
from jaume.omni.config import OmniConfig
from jaume.omni.model import JaumeOmniModel
from train_omni_v2 import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--features", required=True,
                    help="one .pt produced by prepare_omni_features.py")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--text", default="")
    ap.add_argument("--speaker", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="npu")
    ap.add_argument("--max-frames", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--no-kv-cache", action="store_true",
                    help="disable incremental Talker cache (parity/debug path)")
    args = ap.parse_args()

    cfg = OmniConfig.from_dict(json.load(open(args.config, encoding="utf-8")))
    device = resolve_device(args.device)
    tok = AutoTokenizer.from_pretrained(cfg.thinker_path, trust_remote_code=True)
    model = JaumeOmniModel(cfg, load_thinker=True).to(device)
    load_checkpoint(model, args.checkpoint)
    model.eval()

    blob = torch.load(args.features, map_location="cpu")
    text = args.text or ""
    if text:
        text_ids = tok(text, truncation=True, max_length=128,
                       return_tensors="pt")["input_ids"].long().to(device)
    else:
        text_ids = blob["text_ids"].long().unsqueeze(0).to(device)
    attn = torch.ones(1, text_ids.shape[1], dtype=torch.long, device=device)
    spk_ids = None
    if cfg.speaker_num > 0:
        vocab_path = os.path.join(args.checkpoint, "speaker_vocab.json")
        if not os.path.isfile(vocab_path):
            raise FileNotFoundError(
                f"speaker_vocab.json not found in {args.checkpoint}; "
                "regenerate or copy the training speaker vocabulary"
            )
        spk_to_id = json.load(open(vocab_path, encoding="utf-8"))
        if args.speaker:
            if args.speaker not in spk_to_id:
                raise KeyError(
                    f"unknown speaker {args.speaker!r}; "
                    f"available examples: {list(sorted(spk_to_id))[:8]}"
                )
            idx = spk_to_id[args.speaker]
        else:
            idx = 0
        spk_ids = torch.tensor([idx], dtype=torch.long, device=device)

    codes = model.generate_speech_codes(
        input_ids=text_ids,
        attention_mask=attn,
        speaker_ids=spk_ids,
        max_new_frames=args.max_frames,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        use_kv_cache=not args.no_kv_cache,
    )
    mimi = MimiModel.from_pretrained(cfg.codec_path, torch_dtype=torch.float32).to(device).eval()
    # Mimi's decoder always expects its full depth (8 books). A model trained
    # on fewer books still needs the remaining slots filled; repeating the
    # semantic book is the coarse-decode path validated by mimi_cb_test.py
    # (4 books -> CER 0.413 vs 0.295 for all 8).
    native = int(getattr(mimi.config, "num_codebooks", 8) or 8)
    if codes.shape[2] < native:
        pad = codes[:, :, :1].expand(-1, -1, native - codes.shape[2])
        codes = torch.cat([codes, pad], dim=2)
    with torch.no_grad():
        wav = mimi.decode(codes.transpose(1, 2)).audio_values.cpu().float()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    import torchaudio
    torchaudio.save(args.out, wav[0], cfg.codec_sample_rate)
    print(json.dumps({
        "out": os.path.abspath(args.out),
        "frames": int(codes.shape[1]),
        "seconds": float(codes.shape[1] / cfg.codec_frame_rate),
        "speaker": args.speaker,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
