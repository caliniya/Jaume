"""Jaume-omni speech backends.

Two paths, deliberately separated:

* ``cosyvoice`` (production default)
  CosyVoice-300M zero-shot cloning. Works on Ascend through
  ``torch_npu.contrib.transfer_to_npu``; measured RTF ~4.3 on a single
  910B3 and CER 0.0 on a 2/3 utterance clone smoke test. This is the path
  used whenever the caller needs intelligible audio *now*.

* ``codec-lm`` (research)
  The native Jaume-omni Talker over Mimi codebooks. Kept for research: its
  teacher-forced residual-codebook accuracy is still far from usable.

The module keeps every heavy import lazy so importing it costs nothing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

DEFAULT_COSY_ROOT = "/mnt/workspace/cosyvoice_official"
DEFAULT_COSY_MODEL = "pretrained_models/CosyVoice-300M"
DEFAULT_PROMPT_WAV = "asset/zero_shot_prompt.wav"
DEFAULT_PROMPT_TEXT = "希望你以后能够做的比我还好呦。"


@dataclass
class TTSRequest:
    text: str
    out_path: str
    prompt_wav: Optional[str] = None
    prompt_text: Optional[str] = None
    speaker_id: Optional[str] = None
    backend: str = "cosyvoice"
    stream: bool = False


@dataclass
class TTSResult:
    backend: str
    wav_paths: List[str] = field(default_factory=list)
    sample_rate: Optional[int] = None
    audio_seconds: float = 0.0
    gen_seconds: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        return self.gen_seconds / self.audio_seconds if self.audio_seconds else 0.0


class CosyVoiceBackend:
    """Lazy singleton wrapper around CosyVoice zero-shot inference."""

    _instance: "Optional[CosyVoiceBackend]" = None

    def __init__(self, root: str = DEFAULT_COSY_ROOT,
                 model_dir: str = DEFAULT_COSY_MODEL,
                 use_npu: bool = True, fp16: bool = False):
        import sys
        import torch

        self.root = root
        self.use_npu = use_npu
        if use_npu:
            # Must run before CosyVoice caches torch.cuda availability.
            import torch_npu.contrib.transfer_to_npu  # noqa: F401
        sys.path.insert(0, root)
        sys.path.insert(0, os.path.join(root, "third_party", "Matcha-TTS"))
        from cosyvoice.cli.cosyvoice import AutoModel  # noqa: WPS433

        self._model = AutoModel(
            model_dir=os.path.join(root, model_dir), fp16=fp16
        )
        self.sample_rate = self._model.sample_rate
        self.device = str(next(self._model.model.llm.parameters()).device)
        self.fp16 = fp16

    @classmethod
    def get(cls, **kwargs) -> "CosyVoiceBackend":
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance

    def synthesize(self, req: TTSRequest) -> TTSResult:
        import time
        import torchaudio

        prompt_wav = req.prompt_wav or os.path.join(self.root, DEFAULT_PROMPT_WAV)
        prompt_text = req.prompt_text or DEFAULT_PROMPT_TEXT
        if not os.path.isfile(prompt_wav):
            raise FileNotFoundError(prompt_wav)

        base, ext = os.path.splitext(req.out_path)
        ext = ext or ".wav"
        os.makedirs(os.path.dirname(os.path.abspath(req.out_path)) or ".", exist_ok=True)

        start = time.time()
        seconds = 0.0
        paths: List[str] = []
        chunks = self._model.inference_zero_shot(
            req.text, prompt_text, prompt_wav, stream=req.stream
        )
        for i, out in enumerate(chunks):
            path = req.out_path if i == 0 else f"{base}_{i}{ext}"
            torchaudio.save(path, out["tts_speech"].cpu(), self.sample_rate)
            paths.append(path)
            seconds += out["tts_speech"].shape[1] / self.sample_rate
        elapsed = time.time() - start
        return TTSResult(
            backend="cosyvoice",
            wav_paths=paths,
            sample_rate=self.sample_rate,
            audio_seconds=seconds,
            gen_seconds=elapsed,
            meta={"prompt_wav": prompt_wav, "prompt_text": prompt_text,
                  "device": self.device, "fp16": self.fp16},
        )


class CodecLMBackend:
    """Native Jaume-omni Talker. Research path; not yet intelligible."""

    def __init__(self, repo: str, config: str, checkpoint: str,
                 device: str = "npu"):
        raise NotImplementedError(
            "codec-lm free generation is not production ready; use "
            "backend='cosyvoice'. See output/tfdecode_v8 for diagnostics."
        )


def synthesize(req: TTSRequest) -> TTSResult:
    if req.backend == "cosyvoice":
        return CosyVoiceBackend.get().synthesize(req)
    if req.backend == "codec-lm":
        raise NotImplementedError("codec-lm backend is research-only for now")
    raise ValueError(f"unknown backend: {req.backend}")
