"""v6: voice-prompt conditioning for Jaume-omni TTS.

Why this exists (measured, not guessed)
---------------------------------------
A teacher-forced decomposition on the v4 checkpoint gave:

    variant                                    CER
    A  model q0..q7                            0.841
    B  model q0  + ground-truth q1..q7         0.325
    C  ground-truth q0 + model q1..q7          0.847

and per-codebook teacher-forced top-1 accuracy:

    cb0 .258  cb1 .176  cb2 .160  cb3 .121
    cb4 .120  cb5 .096  cb6 .120  cb7 .110
    full-frame (all 8 correct) = 0.029

So the semantic book (cb0) is the *best* learned book, and the residual books
are what destroy the waveform. That is an information problem, not a training
budget problem: Mimi's residual codebooks encode timbre, recording chain and
fine prosody, which cannot be inferred from text plus a 256-d speaker vector.

Every competitive TTS system (CosyVoice2, F5-TTS, Spark-TTS, FishSpeech)
solves this the same way: give the model a short *reference utterance* and let
it copy the voice in-context. We therefore prepend the reference codes of the
same speaker to the Talker input, separated by a learned boundary token, and
predict only the target frames.

Sequence layout
---------------
    [spk][voice prompt codes][boundary][text prefix][start][target codes...]

The voice prompt is *causally visible* to every target position, so timbre
information reaches the residual books without any new attention mechanism.
At inference the caller supplies any reference clip -> zero-shot cloning.

Masking: the prompt is plain context, never a prediction target. `forward_tts`
slices logits to the target span only, so no loss is computed on it.
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional

import torch


def build_speaker_prompts(manifest: str, max_frames: int = 48,
                          min_frames: int = 8,
                          num_codebooks: Optional[int] = None) -> Dict[str, List[List[int]]]:
    """Pick one representative reference clip per speaker.

    Deterministic (lowest sample id) so train/eval agree, and short so the
    prompt does not dominate the sequence.
    """
    by_spk: Dict[str, list] = {}
    root = os.path.dirname(os.path.abspath(manifest))
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_spk.setdefault(rec.get("speaker") or "<unk>", []).append(rec)
    prompts: Dict[str, List[int]] = {}
    for spk, recs in by_spk.items():
        recs = sorted(recs, key=lambda r: str(r.get("id")))
        for rec in recs:
            p = rec["audio"]
            if not os.path.isabs(p):
                p = os.path.join(root, p)
            try:
                blob = torch.load(p, map_location="cpu", weights_only=False)
            except Exception:
                continue
            codes = blob["audio_codes"]
            if codes.shape[0] < min_frames:
                continue
            # Fixed length on purpose. Mimi code 0 is a *valid* codebook entry,
            # so zero-padding variable-length prompts would inject fake audio
            # frames into the reference context. Tiling a short clip is
            # harmless (it repeats the same speaker) and keeps every prompt
            # exactly `max_frames` long, so no padding mask is needed.
            c = codes.long()
            if num_codebooks is not None:
                # Truncate the codebook axis, never reshape it: Mimi emits 8
                # books but the talker may model only the first K.
                if c.shape[1] < num_codebooks:
                    continue
                c = c[:, :num_codebooks]
            n = c.shape[0]
            if n >= max_frames:
                c = c[:max_frames]
            else:
                reps = (max_frames + n - 1) // n
                c = c.repeat(reps, 1)[:max_frames]
            prompts[spk] = c.tolist()
            break
    return prompts


def load_prompt_cache(path: str) -> Dict[str, List[List[int]]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
