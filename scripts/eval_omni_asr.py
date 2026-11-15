#!/usr/bin/env python3
"""Closed-loop intelligibility check for Jaume-omni TTS.

Reference audio features -> Talker generates Mimi codes -> Mimi decodes wav ->
SenseVoice transcribes -> character error rate (CER) against the prompt text.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from jaume.device import resolve_device
from jaume.omni.config import OmniConfig
from jaume.omni.model import JaumeOmniModel
from train_omni_v2 import load_checkpoint


def normalize(text: str) -> str:
    """Strip SenseVoice control tokens (<|zh|>, <|NEUTRAL|>, ...) and punctuation.

    Missing this step silently inflates CER by ~10-30 characters per sentence,
    which made earlier intelligibility numbers look far worse than reality.
    """
    import re
    text = re.sub(r"<\|[^|]*\|>", "", text)
    return re.sub(r"[\s，。！？、,.!?;；:：\"'“”‘’()（）]", "", text)


def cer(ref: str, hyp: str) -> float:
    ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        return 0.0 if not hyp else 1.0
    return 1.0 - difflib.SequenceMatcher(None, ref, hyp).ratio()


def build_prompt_bank(manifest: str, max_frames: int, min_frames: int = 8):
    """speaker -> list of (sample_id, codes[int64 T x K]) for reference clips."""
    root = os.path.dirname(os.path.abspath(manifest))
    bank = {}
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            path = rec["audio"]
            if not os.path.isabs(path):
                path = os.path.join(root, path)
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                continue
            codes = blob["audio_codes"].long()
            if codes.shape[0] < min_frames:
                continue
            if codes.shape[0] >= max_frames:
                codes = codes[:max_frames]
            else:
                reps = (max_frames + codes.shape[0] - 1) // codes.shape[0]
                codes = codes.repeat(reps, 1)[:max_frames]
            bank.setdefault(rec.get("speaker") or "<unk>", []).append((str(rec.get("id")), codes))
    return bank


def pick_prompt(bank, speaker, target_id, device):
    cands = bank.get(speaker) or bank.get("<unk>") or []
    for sid, codes in cands:
        if sid != str(target_id):
            return codes.unsqueeze(0).to(device)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--mimi", default="/mnt/workspace/models/Mimi")
    ap.add_argument("--sensevoice", default="/mnt/workspace/models/SenseVoiceSmall")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--device", default="npu")
    ap.add_argument("--max-frames", type=int, default=128)
    ap.add_argument("--oracle-frames", action="store_true",
                    help="diagnostic only: generate exactly the reference code length")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--prompt", action="store_true",
                    help="v6: condition on a reference clip from the same speaker "
                         "(zero-shot voice cloning). The reference clip is always a "
                         "DIFFERENT utterance than the target, so this is not leakage.")
    ap.add_argument("--prompt-frames", type=int, default=48)
    ap.add_argument("--prompt-source", default=None,
                    help="manifest to draw reference clips from; defaults to --manifest")
    args = ap.parse_args()

    from transformers import AutoTokenizer, MimiModel
    from funasr import AutoModel

    device = resolve_device(args.device)
    cfg = OmniConfig.from_dict(json.load(open(args.config, encoding="utf-8")))
    vocab_path = os.path.join(args.checkpoint, "speaker_vocab.json")
    speaker_to_id = (json.load(open(vocab_path, encoding="utf-8"))
                     if os.path.isfile(vocab_path) else {})
    # The checkpoint stores the speaker embedding, so the model must be built
    # with the same vocabulary size *before* load_checkpoint; otherwise every
    # speaker tensor is reported as unexpected.
    if speaker_to_id and cfg.speaker_num == 0:
        cfg.speaker_num = len(speaker_to_id)
    tok = AutoTokenizer.from_pretrained(cfg.thinker_path, trust_remote_code=True)
    model = JaumeOmniModel(cfg, load_thinker=True).to(device)
    load_checkpoint(model, args.checkpoint)
    model.eval()
    rows = [json.loads(line) for line in open(args.manifest, encoding="utf-8") if line.strip()]
    rows = rows[: args.limit]
    prompt_bank = None
    if args.prompt:
        src = args.prompt_source or args.manifest
        prompt_bank = build_prompt_bank(src, args.prompt_frames)
        print("[prompt] %d speakers, %d clips from %s"
              % (len(prompt_bank), sum(len(v) for v in prompt_bank.values()), src), flush=True)

    mimi = MimiModel.from_pretrained(args.mimi, torch_dtype=torch.float32).to(device).eval()
    asr = AutoModel(model=args.sensevoice, device="cpu", disable_update=True)
    os.makedirs(args.out_dir, exist_ok=True)
    import torchaudio

    results = []
    for row in rows:
        feat_path = row["audio"]
        if not os.path.isabs(feat_path):
            feat_path = os.path.join(os.path.dirname(os.path.abspath(args.manifest)), feat_path)
        blob = torch.load(feat_path, map_location="cpu", weights_only=False)
        text = row.get("text") or ""
        max_frames = args.max_frames
        if args.oracle_frames:
            max_frames = int(blob["audio_codes"].shape[0])
        text_ids = tok(text, truncation=True, max_length=128, return_tensors="pt")["input_ids"].long().to(device)
        attn = torch.ones(1, text_ids.shape[1], dtype=torch.long, device=device)
        spk = row.get("speaker")
        spk_ids = None
        if cfg.speaker_num > 0:
            # Unseen speakers must route to the trained unknown-voice slot.
            # Using a fresh random embedding (the old behaviour) made held-out
            # CER look like 1.0 for a purely mechanical reason.
            idx = speaker_to_id.get(spk, speaker_to_id.get("<unk>", 0))
            spk_ids = torch.tensor([idx], dtype=torch.long, device=device)
        prompt_codes = None
        if prompt_bank is not None:
            prompt_codes = pick_prompt(prompt_bank, spk, row.get("id"), device)
        codes = model.generate_speech_codes(
            input_ids=text_ids, attention_mask=attn,
            speaker_ids=spk_ids, max_new_frames=max_frames,
            temperature=args.temperature, top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            prompt_codes=prompt_codes,
        )
        # Mimi always decodes its full depth. A model trained on fewer books
        # must fill the remaining slots; repeating q0 is the coarse-decode
        # path validated by mimi_cb_test.py (4 books: CER .413 vs .295 @ 8).
        native = int(getattr(mimi.config, "num_codebooks", 8) or 8)
        if codes.shape[2] < native:
            pad = codes[:, :, :1].expand(-1, -1, native - codes.shape[2])
            codes = torch.cat([codes, pad], dim=2)
        with torch.no_grad():
            wav = mimi.decode(codes.transpose(1, 2)).audio_values.cpu().float()
        out = os.path.join(args.out_dir, f"{row.get('id', 'sample')}.wav")
        torchaudio.save(out, wav[0], cfg.codec_sample_rate)
        hyp = asr.generate(
            input=out, cache={}, language="zh", use_itn=True,
            batch_size_s=60,
        )[0]["text"]
        score = cer(text, hyp)
        results.append({"id": row.get("id"), "speaker": spk, "ref": text,
                        "hyp": hyp, "cer": score, "wav": out,
                        "prompt": bool(prompt_codes is not None)})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)

    mean_cer = sum(r["cer"] for r in results) / max(len(results), 1)
    summary = {"checkpoint": os.path.abspath(args.checkpoint),
               "samples": len(results), "mean_cer": mean_cer, "results": results}
    out_json = os.path.join(args.out_dir, "asr_roundtrip.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({"mean_cer": mean_cer, "output": out_json}, ensure_ascii=False))


if __name__ == "__main__":
    main()
