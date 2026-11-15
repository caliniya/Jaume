"""Configuration for the Jaume Omni Thinker-Talker model.

The config deliberately records *both* the frozen component paths and the
trainable dimensions. A checkpoint is therefore not reusable with a different
audio encoder or codec by accident: the loader checks channel/frame contract
before it silently trains a mismatched projector.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List


@dataclass
class OmniConfig:
    # Thinker (Qwen3-VL for the first version)
    thinker_path: str = ""
    thinker_hidden_size: int = 2048
    thinker_num_layers: int = 28
    # Hidden state read by the Talker bridge. The config stores an absolute
    # layer index; -1 means the last transformer layer output.
    bridge_layer: int = 14

    # Audio input: SenseVoice-Small encoder output (verified 512-d, ~16.7 Hz)
    audio_encoder_path: str = ""
    audio_hidden_size: int = 512
    audio_frame_rate: float = 16.7
    audio_projector_hidden: int = 2048

    # Speech output: Mimi, 8 codebooks, 12.5 Hz, 24 kHz
    codec_path: str = ""
    codec_num_codebooks: int = 8
    codec_codebook_size: int = 2048
    codec_frame_rate: float = 12.5
    codec_sample_rate: int = 24000
    # Interleaved (MusicGen-style) decoding: one shared vocabulary predicted
    # in (frame, codebook) order, so residual codebooks see their parents.
    # Parallel heads treat codebooks as independent, which mismatches Mimi's
    # residual-VQ structure.
    codec_interleave: bool = False
    # v7: Moshi-style depth transformer. The Talker runs at frame rate and a
    # small transformer predicts q0..qK-1 along the codebook axis, each
    # conditioned on the codebooks before it. Measured: a single flat softmax
    # could not even memorise 32 samples (full-frame accuracy 3.9%), so the
    # bottleneck is the output topology rather than data or capacity.
    codec_depth: bool = False
    codec_depth_layers: int = 3
    codec_depth_ffn: int = 2048

    # Talker / bridge
    talker_hidden_size: int = 768
    talker_num_layers: int = 4
    talker_num_heads: int = 12
    bridge_hidden_size: int = 768

    # Optional speaker/timbre conditioning for TTS. 0 disables it.
    speaker_num: int = 0
    speaker_embedding_dim: int = 256
    speaker_condition_weight: float = 1.0

    # Talker conditioning (v3). The plain TransformerEncoderLayer has no
    # positional signal, and a text prefix alone decays over long codec
    # streams; both were measured to flatten text conditioning.
    talker_pos_emb: bool = False
    max_positions: int = 4096
    text_reinject: bool = False
    # Weight of codebook 0 in the interleaved loss. cb0 is the only book that
    # carries semantic content; the other seven are acoustic residuals.
    cb0_loss_weight: float = 1.0
    # v4: give the Talker a text vector at every codec frame instead of only
    # a prefix, and randomly blank audio history so text cannot be ignored.
    text_align: bool = False
    history_dropout: float = 0.0
    # v18: lower bound for the pos/text/align conditioning gates. A free
    # scalar gate has a degenerate optimum at 0 (measured: all three gates
    # collapsed), which makes every audio frame see the same input and forces
    # the talker to emit a constant marginal. 0.0 preserves old behaviour.
    gate_min: float = 0.0
    # v20: CosyVoice-style serialized Talker (copied design, see
    # cosyvoice/llm/llm.py:pad_unpad_sequence). Instead of injecting text
    # through resampled/gated additive vectors, the text token embeddings
    # occupy real positions in the Talker sequence:
    #     [sos][speaker][text_0..text_{L-1}][task][f_0..f_{T-2}]
    # The hidden state at [task] predicts f_0 and at f_t predicts f_{t+1}.
    # Causal self-attention lets every speech frame read the whole text, and
    # position embeddings naturally separate text from audio positions. This
    # removes the three measured failure modes at once (gate collapse,
    # interpolation blurring, embedding magnitude mismatch).
    talker_serialized: bool = False
    # v5: standard text->audio cross-attention. Concatenated-prefix and
    # per-frame additive conditioning were both measured to be switched off
    # by the optimiser (gates -> ~0), because codec history alone explained
    # the loss. Cross-attention gives each audio query its own text lookup.
    text_cross_attn: bool = False
    cross_attn_ffn: int = 2048
    # v6: in-context voice prompt. A short reference clip from the target
    # speaker is prepended to the Talker sequence so the residual Mimi
    # codebooks can copy timbre. Measured on v4 without it: full-frame codec
    # accuracy 2.9%, residual-book CER 0.84 even with a perfect cb0.
    voice_prompt: bool = False
    prompt_dropout: float = 0.0

    # Training
    text_loss_weight: float = 1.0
    audio_loss_weight: float = 1.0
    freeze_thinker: bool = True
    unfreeze_last_n_layers: int = 0
    attn_implementation: str = "sdpa"
    torch_dtype: str = "bfloat16"

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["model_type"] = "jaume-omni"
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "OmniConfig":
        known = {f for f in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in known}
        kwargs = {k: v for k, v in d.items() if k in known}
        kwargs["extra"] = extra
        return cls(**kwargs)
