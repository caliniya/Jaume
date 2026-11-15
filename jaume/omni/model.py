"""Jaume Omni: frozen encoders, trainable audio projection and Talker.

Training consumes *precomputed* SenseVoice features and Mimi codes so the NPU
process never imports funasr/torchaudio. That boundary is deliberate: it made
the audio stack reproducible on the Ascend image, where the system torchaudio
ABI is broken.

Sequence layout is [text][audio]. Text loss covers the text span; audio
loss covers only the codec frames. Input feature frames and output codec
frames have different rates, so the model resamples Talker states explicitly
instead of assuming equal lengths.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3VLForConditionalGeneration
from transformers.masking_utils import create_causal_mask

from .config import OmniConfig

# The Talker is a stock nn.TransformerEncoder. In eval mode PyTorch switches on
# its MHA "sparsity fast path", which lowers to
# aten::_transformer_encoder_layer_fwd. That operator has no Ascend kernel and
# silently falls back to CPU, so every eval/generation step would run the whole
# Talker on the host while training stayed on NPU. Disable the fast path
# globally; the per-layer path dispatches to NPU SDPA in both modes.
torch.backends.mha.set_fastpath_enabled(False)


class AudioProjector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HiddenBridge(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CodebookHead(nn.Module):
    """Output [B, T, K, V]; codebooks stay a separate axis."""

    def __init__(self, hidden_size: int, num_codebooks: int, vocab_size: int):
        super().__init__()
        self.num_codebooks = num_codebooks
        self.vocab_size = vocab_size
        self.proj = nn.Linear(hidden_size, num_codebooks * vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return self.proj(x).view(b, t, self.num_codebooks, self.vocab_size)


class CrossConditionBlock(nn.Module):
    """Text->audio cross-attention with a zero-initialised residual output.

    The concatenated-prefix design was measured to be ignored: the Talker
    solved the audio loss from codec history alone, and the conditioning gates
    trained themselves to ~0 (align_gate -3e-4, text_gate 3e-4) on real data.
    Cross-attention gives every audio position its own query into the text
    memory, so alignment is learned per frame instead of being a fixed linear
    resample.

    Both residual branches are zero-initialised. That makes the block an exact
    identity at step 0, so a checkpoint trained without it can be resumed
    without perturbing the acoustic model.
    """

    def __init__(self, d: int, n_heads: int, ffn: int, dropout: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(
            d, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d)
        )
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.zeros_(self.ff[2].weight)
        nn.init.zeros_(self.ff[2].bias)
        # Small non-zero branch scale keeps gradients flowing while barely
        # perturbing the resumed function at step 0.
        self.branch_scale = nn.Parameter(torch.full((1,), 0.1))

    def forward(self, x, memory, memory_mask=None):
        q = self.norm_q(x)
        a, _ = self.attn(
            q, memory, memory,
            key_padding_mask=memory_mask, need_weights=False,
        )
        delta = a + self.ff(self.norm_ff(x))
        # v10 CRITICAL FIX -- unbounded residual (measured, not guessed).
        #
        # On the v9/v10 checkpoint this branch grew the representation at
        # every block: a per-token norm of ~3.2 entered, the FFN branch alone
        # returned ~11.6, and eight stacked blocks multiplied the norm by
        # 6.25x. The Talker's own hidden state was therefore swamped by
        # text-conditioning noise. That is exactly the failure signature we
        # observed: fluent Mandarin that ignores the requested sentence
        # (free-running CER 0.94-1.00) while teacher-forced loss kept falling.
        #
        # Fix: make the residual *scale-matched* to the stream it is added to.
        # The update may shrink but never exceed the current per-token norm,
        # then a small learned gate (init 0.1) sets how much of it is used.
        # Stacking N blocks can then grow the norm by at most (1+tanh(0.1))^N,
        # instead of (3.6)^N.
        x_norm = x.float().norm(dim=-1, keepdim=True).clamp(min=1e-3)
        d_norm = delta.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        delta = delta.float() * (x_norm / d_norm).clamp(max=1.0)
        scale = torch.tanh(self.branch_scale.float())
        return (x.float() + scale * delta).to(x.dtype)


class DepthTransformer(nn.Module):
    """Codebook-axis (depth) transformer, Moshi-style.

    The Talker runs at *frame* rate and produces one hidden state per audio
    frame.  The residual Mimi codebooks are then predicted by this small
    transformer along the codebook axis, where position k sees
    ``h_t`` + ``emb(q_{k-1})``.  A single flat softmax over all K codebooks
    was measured to be the bottleneck: 32 training samples could not be
    memorised (full-frame accuracy 3.9%), so the problem is the output
    topology, not the data volume.
    """

    def __init__(self, d, n_layers, n_heads, ffn, num_codebooks, codebook_size):
        super().__init__()
        self.num_codebooks = num_codebooks
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=ffn,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.pos_emb = nn.Embedding(num_codebooks, d)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        # --- v9: reference-audio cross attention -----------------------
        # The residual Mimi books encode timbre / recording chain, which
        # cannot be inferred from text plus a 256-d speaker vector. Earlier
        # probes showed teacher-forced cb0 ~21% but full-frame only 2.5%,
        # and "model cb0 + ground-truth residual" already reached CER
        # 0.375-0.50. So the residual books need to *copy* a reference
        # utterance instead of guessing. This cross-attention lets every
        # depth position attend to the reference-code embeddings.
        self.ref_norm = nn.LayerNorm(d)
        self.ref_attn = nn.MultiheadAttention(
            d, n_heads, dropout=0.0, batch_first=True
        )
        # v9 gate init. Two failure modes measured on this machine:
        #   gate = 0.0  -> attention params receive zero gradient, branch
        #                  never turns on (val_loss stuck at 6.8412)
        #   gate = -2.0 -> tanh ~= -0.96 injects a *randomly initialised*
        #                  attention output at full strength, val_loss got
        #                  worse (6.8411 vs v8's 6.05)
        # A small non-zero value keeps the gradient path alive while barely
        # perturbing the pretrained function at step 0.
        self.ref_gate = nn.Parameter(torch.full((1,), 0.1))
        self.heads = nn.ModuleList([
            nn.Linear(d, codebook_size, bias=False) for _ in range(num_codebooks)
        ])

    def forward(self, x, ref=None, ref_mask=None):
        """x: [B, K, d] -> list of K logits tensors, each [B, V].

        ref: optional [B, P, d] reference-code memory. When given, each
        depth position attends to it and the result is gated by a learned
        scalar initialised at zero, so an old checkpoint resumes as the
        exact previous function.
        """
        k = x.shape[1]
        causal = torch.triu(
            torch.ones(k, k, device=x.device, dtype=torch.bool), diagonal=1
        )
        out = self.layers(x, mask=causal)
        if ref is not None and ref.numel() > 0:
            key_padding = None
            if ref_mask is not None:
                key_padding = ~ref_mask.bool()
            ctx, _ = self.ref_attn(
                self.ref_norm(out), ref, ref, key_padding_mask=key_padding,
                need_weights=False,
            )
            out = out + torch.tanh(self.ref_gate).to(out.dtype) * ctx
        return [self.heads[i](out[:, i]) for i in range(k)]


class JaumeOmniModel(nn.Module):
    def __init__(self, config: OmniConfig, load_thinker: bool = True):
        super().__init__()
        self.config = config
        self.thinker = None
        self.audio_projector = AudioProjector(
            config.audio_hidden_size,
            config.audio_projector_hidden,
            config.thinker_hidden_size,
        )
        self.bridge = HiddenBridge(config.thinker_hidden_size, config.bridge_hidden_size)
        talker_layer = nn.TransformerEncoderLayer(
            d_model=config.talker_hidden_size,
            nhead=config.talker_num_heads,
            dim_feedforward=config.talker_hidden_size * 4,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.talker = nn.TransformerEncoder(
            talker_layer, num_layers=config.talker_num_layers
        )
        # Learned first frame for the codec stream. It makes the Talker an
        # actual causal next-frame predictor rather than a parallel classifier.
        self.codec_start = nn.Parameter(torch.zeros(1, 1, config.talker_hidden_size))
        # v20 CosyVoice-style serialized layout. See config.talker_serialized.
        self.talker_serialized = bool(getattr(config, "talker_serialized", False))
        if self.talker_serialized:
            # Dedicated task/boundary token marking the text->speech switch,
            # exactly like CosyVoice's `task_id_emb`.
            self.task_token = nn.Parameter(torch.zeros(1, 1, config.talker_hidden_size))
            nn.init.normal_(self.task_token, std=0.02)
        # Learned embedding for previously generated Mimi frames. This is the
        # only audio-history signal the Talker may see at inference time.
        self.code_embedding = nn.Embedding(
            config.codec_num_codebooks * config.codec_codebook_size,
            config.talker_hidden_size,
        )
        # v19: same scale problem as the position embedding. With std=0.02
        # each code embedding has norm ~0.65 against a ~10-norm conditioning
        # stream, so the generated-code history the Talker is supposed to
        # condition on was almost invisible. Match the scale of the other
        # streams; the D==0 sum of 8 books still stays bounded.
        nn.init.normal_(self.code_embedding.weight, std=0.06)
        self.talker_in_proj = (
            nn.Linear(config.bridge_hidden_size, config.talker_hidden_size)
            if config.bridge_hidden_size != config.talker_hidden_size
            else nn.Identity()
        )
        # Speaker/timbre conditioning. Kept separate from the frozen
        # backbone so the same Thinker can drive multiple voices.
        if config.speaker_num > 0:
            self.speaker_embedding = nn.Embedding(
                config.speaker_num, config.speaker_embedding_dim
            )
            self.speaker_proj = nn.Linear(
                config.speaker_embedding_dim, config.talker_hidden_size
            )
        else:
            self.speaker_embedding = None
            self.speaker_proj = None
        self.codebook_head = CodebookHead(
            config.talker_hidden_size,
            config.codec_num_codebooks,
            config.codec_codebook_size,
        )
        # Interleaved (MusicGen-style) decoding shares one vocabulary across
        # all codebooks instead of treating them as independent heads.
        self.codec_interleave = bool(getattr(config, "codec_interleave", False))
        self.flat_head = (
            nn.Linear(config.talker_hidden_size, config.codec_codebook_size, bias=False)
            if self.codec_interleave
            else None
        )
        # --- v7: depth (codebook-axis) transformer ------------------------
        # Decouples "what is said" (frame-rate Talker) from "how it sounds"
        # (residual codebooks). Enabled by config.codec_depth.
        self.codec_depth = bool(getattr(config, "codec_depth", False))
        if self.codec_depth:
            self.depth = DepthTransformer(
                config.talker_hidden_size,
                int(getattr(config, "codec_depth_layers", 3)),
                config.talker_num_heads,
                int(getattr(config, "codec_depth_ffn", 2048)),
                config.codec_num_codebooks,
                config.codec_codebook_size,
            )
        else:
            self.depth = None
        # Predicts "this frame is the last one". Without it, generation always
        # runs to max_new_frames and appends trailing noise after the sentence.
        self.stop_head = nn.Linear(config.talker_hidden_size, 1)
        # --- v3 conditioning fixes -------------------------------------
        # nn.TransformerEncoderLayer carries NO positional information. Without
        # it the Talker cannot tell "token 3 of the text prefix" from "token 3
        # of the codec stream", which measurably flattens text conditioning.
        self.use_pos_emb = bool(getattr(config, "talker_pos_emb", False))
        self.max_positions = int(getattr(config, "max_positions", 4096))
        self.pos_embedding = (
            nn.Embedding(self.max_positions, config.talker_hidden_size)
            if self.use_pos_emb else None
        )
        if self.pos_embedding is not None:
            # v19 CRITICAL FIX (measured): std=0.02 gives a per-position
            # vector norm of ~0.65 in a 1024-d Talker whose text/voice
            # conditioning streams have norm ~9-13. After the Talker's
            # pre-LayerNorm the positional signal was effectively erased:
            # with history dropped, adjacent-frame hidden cosine was 0.989
            # and cb0 top-1 collapsed to 0.3%. Position must be a real
            # signal, so initialise it at the same order of magnitude as the
            # speaker/text streams (norm ~1 per dim before the gate).
            nn.init.normal_(self.pos_embedding.weight, std=0.05)
        # Prefix-only text conditioning decays over a 300+ token codec stream.
        # Re-inject a pooled text vector at every audio position so the
        # condition is present for the whole utterance, not just at the start.
        self.text_reinject = bool(getattr(config, "text_reinject", False))
        self.text_summary_proj = (
            nn.Sequential(
                nn.LayerNorm(config.talker_hidden_size),
                nn.Linear(config.talker_hidden_size, config.talker_hidden_size),
            )
            if self.text_reinject else None
        )
        self.cb0_loss_weight = float(getattr(config, "cb0_loss_weight", 1.0))
        # --- v4: frame-synchronous text conditioning ---------------------
        # A text prefix that only appears at the start of the sequence is
        # measurably ignored: 12.5 Hz Mimi codes are so self-predictable that
        # the Talker solves the loss from audio history alone (measured:
        # swapping the text changed loss by 0.0026 and accuracy by -0.0004).
        # FastSpeech-style TTS avoids this by giving the model a text vector
        # *at every audio frame*. We linearly resample the text prefix onto
        # the codec timeline and add it to each audio-token embedding.
        self.text_align = bool(getattr(config, "text_align", False))
        # Randomly replace a fraction of audio-history embeddings with a
        # learned null vector, so the model cannot rely on history alone.
        self.history_dropout = float(getattr(config, "history_dropout", 0.0))
        self.null_code = (
            nn.Parameter(torch.zeros(1, 1, config.talker_hidden_size))
            if self.history_dropout > 0 else None
        )
        # Zero-initialised scalar gates. Without them, adding randomly
        # initialised position / text vectors on top of an already-trained
        # Talker injects noise into every token and the loss explodes
        # (measured: 9.3 -> 18.0 within 150 overfit steps). With a zero gate
        # the model starts *bit-identical* to the resumed checkpoint and
        # opens each conditioning path only as far as it helps.
        # v18 CRITICAL FIX (measured on v17 @1000/1250):
        #   align_gate = -1.8e-4, text_gate = 1.3e-3, pos_gate = -3.8e-3.
        # All three were driven to zero by the optimiser because codec
        # history alone explains the teacher-forced loss. With the history
        # dropped (the regime generation actually faces) every audio frame
        # then receives a *bit-identical* input: measured adjacent-frame
        # cosine similarity 0.9891, and cb0 top-1 collapsed to 0.31%
        # (0.00% for the first 16 frames). The model could only emit the
        # marginal distribution, so free-running CER stayed 1.0 no matter
        # how long it trained.
        #
        # A free scalar gate has a trivial degenerate optimum at 0, so the
        # conditioning paths must not be allowed to switch themselves off.
        # ``gate_min`` keeps each gate in [gate_min, 1]; the parameter still
        # learns how much of the path to use above that floor.
        self.gate_min = float(getattr(config, "gate_min", 0.0))
        self.pos_gate = (
            nn.Parameter(torch.zeros(1)) if self.pos_embedding is not None else None
        )
        self.text_gate = (
            nn.Parameter(torch.zeros(1)) if self.text_summary_proj is not None else None
        )
        self.align_gate = (
            nn.Parameter(torch.zeros(1)) if self.text_align else None
        )
        # v5: real text->audio cross-attention. Additive on top of the v3/v4
        # conditioning paths, which stay in place (and start gated off).
        self.text_cross_attn = bool(getattr(config, "text_cross_attn", False))
        if self.text_cross_attn:
            self.cross_cond = nn.ModuleList([
                CrossConditionBlock(
                    config.talker_hidden_size,
                    config.talker_num_heads,
                    int(getattr(config, "cross_attn_ffn", 2048)),
                )
                for _ in range(config.talker_num_layers)
            ])
        else:
            self.cross_cond = None
        # --- v6: voice prompt (in-context timbre cloning) ----------------
        # Measured on v4: cb0 top-1 .258 but cb1..cb7 .096-.176 and full-frame
        # accuracy .029. Residual Mimi books encode timbre/recording details
        # that text + a 256-d speaker vector cannot specify. Prepending the
        # reference codes of the same speaker gives the Talker a concrete
        # timbre to copy, which is how CosyVoice2 / F5-TTS / Spark-TTS work.
        self.voice_prompt = bool(getattr(config, "voice_prompt", False))
        self.prompt_dropout = float(getattr(config, "prompt_dropout", 0.0))
        self.prompt_boundary = (
            nn.Parameter(torch.zeros(1, 1, config.talker_hidden_size))
            if self.voice_prompt else None
        )
        if load_thinker:
            self.load_thinker()

    def load_thinker(self) -> None:
        cfg = self.config
        if not cfg.thinker_path or not os.path.isdir(cfg.thinker_path):
            raise FileNotFoundError(f"thinker_path not found: {cfg.thinker_path!r}")
        dtype = torch.bfloat16 if cfg.torch_dtype == "bfloat16" else torch.float32
        self.thinker = Qwen3VLForConditionalGeneration.from_pretrained(
            cfg.thinker_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            attn_implementation=cfg.attn_implementation,
        )
        if cfg.freeze_thinker:
            for p in self.thinker.parameters():
                p.requires_grad_(False)
        n = cfg.unfreeze_last_n_layers
        if n > 0:
            layers = self.thinker.model.language_model.layers
            for layer in layers[-n:]:
                for p in layer.parameters():
                    p.requires_grad_(True)
            for p in self.thinker.model.language_model.norm.parameters():
                p.requires_grad_(True)
            for p in self.thinker.lm_head.parameters():
                p.requires_grad_(True)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _resample_time(self, x: torch.Tensor, target_len: int, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Linear time resample of [B,T,D] to target_len.

        This is only a shape adapter before the Talker. It has no parameters
        and does not pretend to learn alignment; the Talker and bridge learn
        the semantic mapping from the resampled sequence plus codec targets.
        """
        if x.shape[1] == target_len:
            return x
        b, t, d = x.shape
        # v19 CRITICAL FIX (measured): linear interpolation destroys the
        # token-level distinctions the Talker needs.
        #   raw prefix adjacent-token cosine          = 0.385
        #   after F.interpolate to 45 frames           = 0.988
        # So every audio frame received an almost identical text vector.
        # Combined with the additive gates collapsing to 0 this made the
        # per-frame Talker input constant (adjacent-frame hidden cosine
        # 0.989) and cb0 top-1 fell to 0.31%: the model could only emit the
        # marginal. Linear resampling is the wrong operator for text->frame
        # alignment because it averages across token boundaries.
        #
        # Instead, do monotonic *nearest* expansion: every text token owns a
        # contiguous run of frames, so the frame vector equals a real token
        # embedding and adjacent tokens are still distinguishable. This is
        # the standard duration-expansion step in FastSpeech-style TTS and
        # keeps the conditioning categorical rather than blurred.
        #
        # ``mode_nearest=True`` is used by training (mask supplied) and
        # generation (mask supplied); the no-mask branch keeps the old
        # interpolation for backwards compatibility.
        nearest = bool(getattr(self, "text_align_nearest", True)) and mask is not None
        if mask is not None:
            outs = []
            for i in range(b):
                n = int(mask[i].sum().item())
                if n == 0:
                    outs.append(x.new_zeros(target_len, d))
                    continue
                xi = x[i, :n]
                if nearest:
                    # Proportional duration per token, at least one frame.
                    idx = torch.linspace(
                        0, n, target_len + 1, device=x.device, dtype=torch.float32
                    )
                    centers = ((idx[:-1] + idx[1:]) * 0.5).long().clamp(0, n - 1)
                    outs.append(xi[centers].to(x.dtype))
                else:
                    yi = F.interpolate(
                        xi.transpose(0, 1).float().unsqueeze(0),
                        size=target_len, mode="linear", align_corners=False,
                    )
                    outs.append(yi.squeeze(0).transpose(0, 1).to(x.dtype))
            return torch.stack(outs, dim=0)
        xi = x.transpose(1, 2)
        yi = F.interpolate(xi.float(), size=target_len, mode="linear", align_corners=False)
        return yi.transpose(1, 2).to(x.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        audio_features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        audio_input_mask: Optional[torch.Tensor] = None,
        text_labels: Optional[torch.Tensor] = None,
        text_segment_len: Optional[int] = None,
        audio_codes: Optional[torch.Tensor] = None,
        audio_codes_mask: Optional[torch.Tensor] = None,
        speaker_ids: Optional[torch.Tensor] = None,
        prompt_codes: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
    ):
        if attention_mask is None:
            attention_mask = torch.ones(
                input_ids.shape[0], input_ids.shape[1],
                device=input_ids.device, dtype=torch.long,
            )
        # Text-only prefix for the speech branch. The audio feature branch is
        # reserved for audio understanding, never for predicting the same
        # utterance's codes (that would be a reconstruction shortcut).
        losses = {}
        total = None

        if text_labels is not None and self.config.text_loss_weight > 0:
            text_embeds = self.thinker.model.language_model.embed_tokens(input_ids)
            out = self.thinker(
                inputs_embeds=text_embeds,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            # Causal LM objective: position t predicts token t+1. Predicting
            # text_labels[t] from logits[t] would leak the answer.
            n = text_segment_len if text_segment_len is not None else input_ids.shape[1]
            logits = out.logits[:, : max(n - 1, 1), :]
            targets = text_labels[:, 1:n]
            text_loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
            losses["text"] = text_loss.detach()
            total = self.config.text_loss_weight * text_loss if total is None else total + self.config.text_loss_weight * text_loss

        if audio_codes is not None:
            audio_loss, parts = self.forward_tts(
                input_ids=input_ids,
                audio_codes=audio_codes,
                text_mask=attention_mask.bool(),
                audio_codes_mask=audio_codes_mask,
                speaker_ids=speaker_ids,
                prompt_codes=prompt_codes,
                prompt_mask=prompt_mask,
            )
            losses["audio"] = parts["audio"]
            total = (self.config.audio_loss_weight * audio_loss
                     if total is None else total + self.config.audio_loss_weight * audio_loss)

        if total is None:
            raise ValueError("forward needs text_labels and/or audio_codes")
        return total, losses

    def _encode_text_prefix(self, input_ids: torch.Tensor,
                            attention_mask: torch.Tensor) -> torch.Tensor:
        """Frozen Thinker prefix, evaluated only up to ``bridge_layer``.

        No audio features enter this path. That is deliberate: the Talker must
        learn text -> speech, not copy the reference waveform.

        The stock ``Qwen3VLTextModel.forward`` always runs all 28 layers and
        finishes with a final RMSNorm. TTS only consumes layer
        ``bridge_layer`` (15 by default), so running the remaining layers is
        pure waste. When the Thinker is frozen we can also detach the prefix:
        no gradient is needed through a fixed feature extractor.
        """
        lm = self.thinker.model.language_model
        text_embeds = lm.embed_tokens(input_ids)
        # hidden_states[k] is the output after layer k-1: index 14 means
        # exactly the first 14 decoder layers, not 15.
        stop = max(0, min(self.config.bridge_layer, len(lm.layers)))
        frozen = not any(p.requires_grad for p in lm.parameters())

        with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen):
            position_ids = torch.arange(
                text_embeds.shape[1], device=text_embeds.device
            ).view(1, 1, -1).expand(4, text_embeds.shape[0], -1)
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
            causal = create_causal_mask(
                config=lm.config,
                inputs_embeds=text_embeds,
                attention_mask=attention_mask,
                past_key_values=None,
                position_ids=text_position_ids,
            )
            hidden = text_embeds
            position_embeddings = lm.rotary_emb(hidden, position_ids)
            for layer in lm.layers[:stop]:
                hidden = layer(
                    hidden,
                    attention_mask=causal,
                    position_ids=text_position_ids,
                    past_key_values=None,
                    position_embeddings=position_embeddings,
                )
        if frozen:
            hidden = hidden.detach()
        return self.talker_in_proj(self.bridge(hidden))

    def _gate(self, param):
        """Map a raw gate parameter into [gate_min, 1].

        With gate_min == 0 this is exactly the old ``param`` behaviour
        (raw value used directly with tanh-free scaling), so older
        checkpoints and configs keep their previous semantics; with
        gate_min > 0 the gate can never collapse to zero.
        """
        if param is None:
            return None
        if self.gate_min <= 0.0:
            return param
        floor = min(max(self.gate_min, 0.0), 0.999)
        return floor + (1.0 - floor) * torch.sigmoid(param)

    def _add_pos(self, x: torch.Tensor, start: int = 0) -> torch.Tensor:
        """Add learned absolute positions [start, start+len)."""
        if self.pos_embedding is None:
            return x
        n = x.shape[1]
        pos = torch.arange(start, start + n, device=x.device)
        pos = pos.clamp(max=self.max_positions - 1)
        emb = self.pos_embedding(pos)[None].to(x.dtype)
        # v20: in the serialized layout, position is what separates text
        # positions from speech positions. A learned scalar gate here has a
        # degenerate optimum at 0 (measured on v17), which erases the entire
        # text/speech boundary. Bypass the gate in this mode.
        if not self.talker_serialized:
            gate = self._gate(self.pos_gate)
            if gate is not None:
                emb = emb * gate.to(x.dtype)
        return x + emb

    def _align_text(self, prefix: torch.Tensor, text_mask: Optional[torch.Tensor],
                   n_frames: int) -> Optional[torch.Tensor]:
        """Resample the text prefix onto the codec frame timeline.

        Returns [B, n_frames, H] or None when disabled. The resample is masked
        so padded text tokens never bleed into the alignment.
        """
        if not self.text_align:
            return None
        m = None
        if text_mask is not None:
            m = text_mask.bool()[:, : prefix.shape[1]]
        ft = self._resample_time(prefix, n_frames, m)
        gate = self._gate(self.align_gate)
        if gate is not None:
            ft = ft * gate.to(ft.dtype)
        return ft

    def _drop_history(self, x: torch.Tensor, n_cb: int) -> torch.Tensor:
        """Drop *cross-frame* audio history, never within-frame codebooks.

        Token layout is [frame0 q0..q7][frame1 q0..q7]... Position p predicts
        token p+1, i.e. frame ``(p+1)//n_cb``. Residual codebooks q1..q7 are
        only decodable from their own q0..q(k-1), so dropping those would make
        the task impossible rather than harder. We therefore blank whole
        *previous frames* with probability ``history_dropout`` and keep the
        current frame intact. This removes the "just extrapolate the previous
        audio" shortcut while leaving the codec's own structure learnable.
        """
        # v18: validation must measure the same regime generation faces.
        # ``history_dropout`` is a *training-only* stochastic mask, so plain
        # eval() silently tests the easy "copy the previous frame" path and
        # reports a val_loss that keeps improving while free-running CER
        # stays 1.0. ``force_hist_drop`` lets the trainer evaluate with the
        # text-only regime (e.g. 1.0 = blank all cross-frame history).
        force = getattr(self, "force_hist_drop", None)
        if force is not None:
            hd = float(force)
        else:
            hd = float(self.history_dropout)
            if not self.training:
                return x
        if self.null_code is None or hd <= 0:
            return x
        bsz, total, _ = x.shape
        n_frames = total // n_cb
        # Per-frame keep decision, shared by all codebooks of that frame.
        keep_frame = (
            torch.rand(bsz, n_frames, 1, device=x.device) >= hd
        )
        keep_frame = keep_frame.repeat_interleave(n_cb, dim=1)  # [B, total, 1]
        # A position may only be dropped if it belongs to a frame strictly
        # before its target frame. The last codebook of frame f predicts
        # frame f+1's q0, so frame f itself may be dropped for that position.
        pos_frame = torch.arange(total, device=x.device) // n_cb
        target_frame = ((torch.arange(total, device=x.device) + 1) // n_cb).clamp(max=n_frames - 1)
        droppable = (pos_frame < target_frame).view(1, total, 1)
        drop = (~keep_frame) & droppable
        return torch.where(drop, self.null_code.to(x.dtype), x)

    def _prompt_span(self, prompt_codes, voice_tok, prompt_mask=None):
        """Embed reference codes and mark the span with a boundary token.

        Returns (prompt_tokens, boundary). Both are None when no prompt is
        supplied, so callers that never use voice cloning are unaffected.

        ``prompt_mask`` is [B, P]. Rows without a reference clip (unseen
        speakers) are zeroed out; Mimi code 0 is a valid entry, so padding a
        missing prompt with zeros would otherwise look like real audio.
        """
        if not self.voice_prompt or prompt_codes is None:
            return None, None
        if prompt_codes.numel() == 0:
            return None, None
        if self.training and self.prompt_dropout > 0:
            # Per-sample dropout. A single scalar draw here would drop the
            # whole batch together, so 35% dropout would behave like 0% or
            # 100% on any given step and the text-only path would barely get
            # trained. That is exactly what let v6 learn to continue the
            # reference clip instead of reading the text.
            keep = (torch.rand(prompt_codes.shape[0], device=prompt_codes.device)
                    >= self.prompt_dropout)
            if not bool(keep.any()):
                return None, None
            prompt_codes = prompt_codes * keep[:, None, None].to(prompt_codes.dtype)
            if prompt_mask is None:
                prompt_mask = keep[:, None].expand(-1, prompt_codes.shape[1])
            else:
                prompt_mask = prompt_mask * keep[:, None].to(prompt_mask.dtype)
        if self.codec_depth:
            p = self._embed_codes(prompt_codes) + voice_tok
        else:
            p = self._embed_flat_codes(prompt_codes) + voice_tok
        b = self.prompt_boundary.expand(prompt_codes.shape[0], -1, -1).to(p.dtype)
        if prompt_mask is not None:
            keep = prompt_mask.bool()[:, : prompt_codes.shape[1]]
            # Expand to per-token rows: [B, P*K] (or one per frame in depth mode).
            if not self.codec_depth:
                keep = keep.repeat_interleave(prompt_codes.shape[2], dim=1)
            p = p * keep.unsqueeze(-1).to(p.dtype)
            has = keep.any(dim=1, keepdim=True).to(p.dtype).unsqueeze(-1)
            b = b * has
        return p, b

    def _cross_condition(self, h, prefix, text_mask):
        """Apply the text->audio cross-attention stack to hidden states."""
        if self.cross_cond is None:
            return h
        mem_mask = None
        if text_mask is not None:
            mem_mask = ~text_mask.bool()[:, : prefix.shape[1]]
        for blk in self.cross_cond:
            h = blk(h, prefix.to(h.dtype), mem_mask)
        return h

    def _text_summary(self, prefix: torch.Tensor,
                      text_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Masked mean of the text prefix, projected to one conditioning vector."""
        if not self.text_reinject:
            return None
        if text_mask is None:
            pooled = prefix.mean(dim=1)
        else:
            m = text_mask.bool()[:, : prefix.shape[1]]
            w = m.to(prefix.dtype).unsqueeze(-1)
            pooled = (prefix * w).sum(1) / w.sum(1).clamp(min=1.0)
        vec = self.text_summary_proj(pooled.to(prefix.dtype))
        gate = self._gate(self.text_gate)
        if gate is not None:
            vec = vec * gate.to(vec.dtype)
        return vec

    def _speaker_vector(self, speaker_ids, bsz: int, device, dtype):
        if self.speaker_embedding is None:
            return torch.zeros(bsz, self.config.talker_hidden_size,
                               device=device, dtype=dtype)
        if speaker_ids is None:
            raise ValueError("speaker_ids are required when speaker conditioning is enabled")
        return self.speaker_proj(
            self.speaker_embedding(speaker_ids.to(device))
        ).to(dtype)

    def _embed_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """Sum per-codebook embeddings for codes [B,T,K] -> [B,T,H]."""
        bsz, steps, n_cb = codes.shape
        offsets = torch.arange(
            n_cb, device=codes.device, dtype=codes.dtype
        ) * self.config.codec_codebook_size
        idx = codes + offsets.view(1, 1, n_cb)
        return self.code_embedding(idx).sum(dim=2)

    def _embed_flat_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """Interleaved embedding: [B,T,K] -> [B,T*K,H] with codebook offsets."""
        bsz, steps, n_cb = codes.shape
        offsets = torch.arange(
            n_cb, device=codes.device, dtype=codes.dtype
        ) * self.config.codec_codebook_size
        idx = codes + offsets.view(1, 1, n_cb)
        return self.code_embedding(idx).reshape(bsz, steps * n_cb, -1)

    def _embed_codes_percb(self, codes: torch.Tensor) -> torch.Tensor:
        """[B,T,K] -> [B,T,K,H] keeping the codebook axis (no summation)."""
        b, t, k = codes.shape
        offsets = torch.arange(k, device=codes.device, dtype=codes.dtype)
        idx = codes + offsets.view(1, 1, k) * self.config.codec_codebook_size
        return self.code_embedding(idx)

    def _depth_inputs(self, h: torch.Tensor, codes: Optional[torch.Tensor]) -> torch.Tensor:
        """Build depth-transformer inputs [B,T,K,H].

        Position 0 is the bare frame state and predicts q0.  Position k>0 is
        ``h_t + emb(q_{k-1}) + pos_k`` and predicts q_k.  When ``codes`` is
        None (inference) only the frame state and position vectors are used.
        """
        b, t, d = h.shape
        k = self.config.codec_num_codebooks
        base = h[:, :, None, :] + self.depth.pos_emb.weight[:k].view(1, 1, k, d).to(h.dtype)
        if codes is None or k == 1:
            return base
        emb = self._embed_codes_percb(codes[:, :, : k - 1]).to(h.dtype)
        return torch.cat([base[:, :, :1], base[:, :, 1:] + emb], dim=2)

    def _ref_memory(self, prompt_codes: Optional[torch.Tensor],
                    dtype: torch.dtype) -> Optional[torch.Tensor]:
        """[B,P,K] reference codes -> [B,P,H] memory for the depth stack.

        v15 CRITICAL FIX (measured): ``_depth_logits`` expands this memory to
        [B*T, P, H] before the cross attention because every audio frame
        attends to the same reference clip. That expansion multiplies the
        gradient reaching the shared code embedding by B*T (~1,440x for
        batch 32 x 45 frames), which blew ``depth.ref_attn.in_proj_weight``
        up from |w|~1 to |w|~104 and then to non-finite updates. The
        reference memory is a *timbre lookup*, not something that needs to
        train the code embedding through this path, so we detach it.
        """
        if prompt_codes is None or prompt_codes.numel() == 0:
            return None
        with torch.no_grad():
            mem = self._embed_codes(prompt_codes.long()).to(dtype)
        return mem.detach()

    def _depth_logits(self, h: torch.Tensor, codes: Optional[torch.Tensor],
                      ref: Optional[torch.Tensor] = None,
                      ref_mask: Optional[torch.Tensor] = None):
        """[B,T,H] (+ optional [B,T,K] targets) -> list of K [B,T,V].

        ``ref`` is an optional [B,P,H] memory of reference-code embeddings.
        """
        b, t, d = h.shape
        x = self._depth_inputs(h, codes).reshape(b * t, self.config.codec_num_codebooks, d)
        if ref is not None and ref.numel() > 0 and ref.shape[0] == b and b * t != b:
            ref = ref[:, None].expand(b, t, -1, -1).reshape(b * t, ref.shape[1], d)
            if ref_mask is not None:
                ref_mask = ref_mask[:, None].expand(b, t, -1).reshape(b * t, -1)
        per_pos = self.depth(x, ref=ref, ref_mask=ref_mask)
        return [lg.reshape(b, t, -1) for lg in per_pos]

    def _sample_depth(self, h: torch.Tensor, temperature: float = 1.0,
                      top_k: int = 0, repetition_penalty: float = 1.0,
                      ref: Optional[torch.Tensor] = None,
                      ref_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Autoregressive sampling over the codebook axis for one frame.

        h: [B,H] (single frame). Returns [B,K] int64.
        """
        b = h.shape[0]
        k = self.config.codec_num_codebooks
        x = [h + self.depth.pos_emb.weight[0].to(h.dtype)]
        codes = []
        for i in range(k):
            cur = torch.stack(x, dim=1)                       # [B, i+1, H]
            # v9 inference fix: go through DepthTransformer.forward so the
            # reference cross-attention trained in forward_tts is also applied
            # at generation time. Calling self.depth.layers directly bypassed
            # ref_attn: train and inference then computed different functions,
            # which is why free-running audio stayed unintelligible (CER .94)
            # while teacher-forced loss kept improving.
            logits = self.depth(cur, ref=ref, ref_mask=ref_mask)[-1]
            if repetition_penalty and repetition_penalty != 1.0 and codes:
                for bi in range(b):
                    logits[bi, torch.unique(torch.stack([c[bi] for c in codes]))] /= repetition_penalty
            if temperature and temperature != 1.0:
                logits = logits / temperature
            if top_k and top_k > 0:
                vals, idxs = torch.topk(logits, top_k, dim=-1)
                filt = torch.full_like(logits, float("-inf"))
                filt.scatter_(-1, idxs, vals)
                logits = filt
            nxt = torch.multinomial(torch.softmax(logits.float(), -1), 1)[:, 0]
            codes.append(nxt)
            if i + 1 < k:
                off = i * self.config.codec_codebook_size
                x.append(
                    h + self.code_embedding(nxt + off) .to(h.dtype)
                    + self.depth.pos_emb.weight[i + 1].to(h.dtype)
                )
        return torch.stack(codes, dim=1)

    def _forward_tts_serialized(self, input_ids, audio_codes, text_mask,
                                audio_codes_mask=None, speaker_ids=None,
                                prompt_codes=None, prompt_mask=None):
        """CosyVoice-style serialized layout (v20).

        Copied from ``cosyvoice/llm/llm.py::pad_unpad_sequence``: text and
        speech tokens live in ONE causal sequence instead of being injected
        through resampled/gated additive vectors::

            [voice][text_0 .. text_{L-1}][task][f_0 .. f_{T-1}]

        The hidden state at ``task`` predicts ``f_0``, the hidden state that
        holds ``f_t`` predicts ``f_{t+1}``, and the hidden state holding
        ``f_{T-1}`` predicts EOS through ``stop_head``.  This removes the
        three measured failure modes at once (gate collapse, interpolation
        blurring, embedding magnitude mismatch).
        """
        bsz, n_frames, _ = audio_codes.shape
        prefix = self._encode_text_prefix(input_ids, text_mask.long())
        prefix_len = prefix.shape[1]
        voice = self._speaker_vector(speaker_ids, bsz, prefix.device, prefix.dtype)
        voice_tok = voice[:, None, :]

        # Speaker/task token marks the text -> speech boundary, exactly like
        # CosyVoice's ``task_id_emb``.  The speaker vector is added to every
        # audio token so timbre conditions the whole generated stream.
        task = self.task_token.expand(bsz, -1, -1).to(prefix.dtype) + voice_tok
        audio_tok = self._embed_codes(audio_codes) + voice_tok

        seq = torch.cat([voice_tok, prefix, task, audio_tok], dim=1)
        seq = self._add_pos(seq)

        total = seq.shape[1]
        causal = torch.triu(
            torch.ones(total, total, device=seq.device, dtype=torch.bool),
            diagonal=1,
        )
        # Mask padded *text* keys only; speech positions always attend to the
        # real text tokens before them.
        pad = (~text_mask.bool())[:, :prefix_len]
        pad_full = torch.zeros(bsz, total, device=seq.device, dtype=torch.bool)
        pad_full[:, 1:1 + prefix_len] = pad
        mask = causal | pad_full[:, None, :]
        n_heads = self.talker.layers[0].self_attn.num_heads
        mask = mask[:, None, :, :].expand(bsz, n_heads, total, total)
        mask = mask.reshape(bsz * n_heads, total, total)

        out = self.talker(seq, mask=mask)

        # Hidden[task] ... hidden[f_{T-2}] each predict one speech frame.
        audio_start = 1 + prefix_len
        h = out[:, audio_start:audio_start + n_frames]
        if self.cross_cond is not None:
            h = self._cross_condition(h, prefix, text_mask)

        if audio_codes_mask is None:
            valid = torch.ones(bsz, n_frames, device=seq.device, dtype=torch.bool)
        else:
            valid = audio_codes_mask.bool()

        if self.codec_depth:
            n_cb = self.config.codec_num_codebooks
            ref_mem = self._ref_memory(prompt_codes, h.dtype) if prompt_codes is not None else None
            ref_pad = None
            if ref_mem is not None and prompt_mask is not None:
                ref_pad = prompt_mask[:, :ref_mem.shape[1]]
            per_cb = self._depth_logits(h, audio_codes, ref=ref_mem, ref_mask=ref_pad)
            code_loss = h.new_zeros(())
            for i in range(n_cb):
                lg = per_cb[i][valid]
                tg = audio_codes[:, :, i][valid]
                wi = self.cb0_loss_weight if i == 0 else 1.0
                code_loss = code_loss + wi * F.cross_entropy(lg, tg)
            code_loss = code_loss / (n_cb - 1 + self.cb0_loss_weight)
        else:
            logits = self.flat_head(h) if self.flat_head is not None else self.codebook_head(h)
            code_loss = F.cross_entropy(
                logits[valid].reshape(-1, logits.shape[-1]),
                audio_codes[valid].reshape(-1),
            )

        # EOS supervision.  Positions audio_start..audio_start+len predict the
        # next speech frame; the position holding f_{len-1} predicts EOS.
        lengths = valid.long().sum(dim=1).clamp(min=1)
        max_len = int(lengths.max().item())
        stop_positions = out[:, audio_start:audio_start + max_len]
        stop_logits = self.stop_head(stop_positions).squeeze(-1)
        stop_target = torch.zeros_like(stop_logits)
        rows = torch.arange(bsz, device=seq.device)
        # Hidden[f_{L-1}] is the position that predicts the next token, EOS.
        stop_target[rows, lengths - 1] = 1.0
        stop_valid = (
            torch.arange(max_len, device=seq.device)[None, :]
            <= (lengths - 1)[:, None]
        )
        stop_loss = F.binary_cross_entropy_with_logits(
            stop_logits, stop_target, reduction="none",
        )
        stop_loss = (stop_loss * stop_valid.to(stop_loss.dtype)).sum() / stop_valid.sum()

        audio_loss = code_loss + 0.2 * stop_loss
        return audio_loss, {"audio": code_loss.detach(),
                            "stop": stop_loss.detach()}

    def forward_tts(
        self,
        input_ids: torch.Tensor,
        audio_codes: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        audio_codes_mask: Optional[torch.Tensor] = None,
        speaker_ids: Optional[torch.Tensor] = None,
        prompt_codes: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
    ):
        """Teacher-forced text-to-speech objective.

        Talker input layout:
            [speaker token][text prefix][start][code_0][code_1]...
        Position at ``start`` predicts frame 0; the position holding ``code_t``
        predicts frame ``t+1``. Reference audio features are never used.
        """
        if text_mask is None:
            text_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if self.talker_serialized:
            return self._forward_tts_serialized(
                input_ids=input_ids, audio_codes=audio_codes,
                text_mask=text_mask, audio_codes_mask=audio_codes_mask,
                speaker_ids=speaker_ids, prompt_codes=prompt_codes,
                prompt_mask=prompt_mask,
            )
        bsz, n_frames, _ = audio_codes.shape
        prefix = self._encode_text_prefix(input_ids, text_mask.long())
        prefix_len = prefix.shape[1]
        text_vec = self._text_summary(prefix, text_mask)
        voice = self._speaker_vector(speaker_ids, bsz, prefix.device, prefix.dtype)
        voice_tok = voice[:, None, :]
        start = self.codec_start.expand(bsz, -1, -1).to(prefix.dtype) + voice_tok

        # Text conditioned at every audio frame (v4). This is what forces the
        # Talker to actually read the text instead of extrapolating audio.
        frame_text = self._align_text(prefix, text_mask, n_frames)
        prompt_tokens, prompt_boundary = self._prompt_span(
            prompt_codes, voice_tok, prompt_mask
        )
        prompt_len = 0 if prompt_tokens is None else prompt_tokens.shape[1] + 1
        n_cb = audio_codes.shape[2]

        if self.codec_interleave and not self.codec_depth:
            # Interleaved: token order is (frame0 q0..qK-1, frame1 q0..qK-1).
            # Position holding (t,k) predicts (t,k+1); position holding the
            # final codebook of frame t predicts frame t+1 codebook 0.
            flat = self._embed_flat_codes(audio_codes) + voice_tok
            # Dropout masks *audio history only*. Applying it after adding
            # frame_text would also delete the text condition on 15% of the
            # frames, which is exactly the signal we are forcing the model
            # to use.
            flat = self._drop_history(flat, n_cb)
            # Position p in the sequence predicts flat token p+1. So the
            # conditioning attached to a position must describe the frame of
            # its *target*, i.e. flat index p+1 -> frame (p+1)//n_cb. The
            # `start` position predicts flat token 0, hence frame 0.
            prev = flat[:, :-1]
            if frame_text is not None:
                target_frame = torch.arange(
                    1, n_frames * n_cb, device=flat.device
                ) // n_cb
                start = start + frame_text[:, :1, :]
                prev = prev + frame_text[:, target_frame, :]
            seq = torch.cat([voice_tok, prefix, start, prev], dim=1)
        else:
            if n_frames > 0:
                prev = self._embed_codes(audio_codes[:, :-1]) + voice_tok
                # Same shortcut suppression as the interleaved path: blank
                # whole previous frames so the model cannot ignore the text.
                # v18: honour force_hist_drop so validation can measure the
                # text-only regime instead of the copy-history shortcut.
                force = getattr(self, "force_hist_drop", None)
                hd = float(force) if force is not None else float(self.history_dropout)
                apply_hd = force is not None or self.training
                if self.null_code is not None and hd > 0 and apply_hd:
                    keep = (torch.rand(bsz, n_frames - 1, 1, device=prev.device) >= hd)
                    prev = torch.where(keep, prev, self.null_code.to(prev.dtype))
            else:
                prev = prefix.new_zeros(bsz, 0, self.config.talker_hidden_size)
            # v7 frame-text fix: the depth path used to skip frame_text
            # entirely. Training therefore never saw the per-frame text
            # condition that inference adds, and align_gate stayed at zero.
            # The start position predicts frame 0; prev[t] predicts frame t+1.
            if frame_text is not None:
                start = start + frame_text[:, :1, :]
                if n_frames > 1:
                    prev = prev + frame_text[:, 1:n_frames, :]
            seq = torch.cat([voice_tok, prefix, start, prev], dim=1)
        if prompt_tokens is not None:
            seq = torch.cat(
                [voice_tok, prompt_tokens, prompt_boundary, seq[:, 1:]], dim=1
            )
        # Positions make the prefix/codec boundary and the frame order
        # explicit; the encoder itself is position-free.
        seq = self._add_pos(seq)
        if text_vec is not None:
            # Re-apply the text condition over the whole audio stream.
            audio_from = 1 + prompt_len + prefix_len
            seq = torch.cat(
                [seq[:, :audio_from], seq[:, audio_from:] + text_vec[:, None, :]],
                dim=1,
            )
        total = seq.shape[1]
        causal = torch.triu(
            torch.ones(total, total, device=seq.device, dtype=torch.bool), diagonal=1
        )
        pad = (~text_mask.bool())[:, :prefix_len]
        pad_full = torch.zeros(bsz, total, device=seq.device, dtype=torch.bool)
        pad_full[:, 1 + prompt_len:1 + prompt_len + prefix_len] = pad
        mask = causal | pad_full[:, None, :]
        # MHA expects [B*heads, L, L] for a per-sample mask.
        n_heads = self.talker.layers[0].self_attn.num_heads
        mask = mask[:, None, :, :].expand(bsz, n_heads, total, total)
        mask = mask.reshape(bsz * n_heads, total, total)

        talker_out = self.talker(seq, mask=mask)
        audio_start = 1 + prompt_len + prefix_len
        if self.cross_cond is not None:
            n_audio = n_frames * (n_cb if (self.codec_interleave and not self.codec_depth) else 1)
            cond = self._cross_condition(
                talker_out[:, audio_start:audio_start + n_audio],
                prefix, text_mask,
            )
            talker_out = torch.cat(
                [talker_out[:, :audio_start], cond,
                 talker_out[:, audio_start + n_audio:]],
                dim=1,
            )
        if self.codec_interleave and not self.codec_depth:
            out = talker_out[:, audio_start:audio_start + n_frames * n_cb]
            logits = self.flat_head(out)
            # Alignment: the learned `start` position predicts flat token 0;
            # the position holding flat token i predicts flat token i+1.
            # `seq` contains start + flat[:-1] (N positions), so every one of
            # those N positions has a valid next-token target in `flat`.
            # An earlier version dropped the last logit and paired the
            # remaining predicts with flat[1:], which trained the model to
            # predict "two tokens ahead". Overfitting looked perfect while
            # free-running generation stayed unintelligible.
            pred = logits.reshape(-1, logits.shape[-1])
            target = audio_codes.reshape(bsz, -1).reshape(-1)
            loss_mask = torch.ones_like(target, dtype=torch.bool)
            if audio_codes_mask is not None:
                frame_valid = audio_codes_mask.bool()
                tok_valid = frame_valid.repeat_interleave(n_cb, dim=1).reshape(-1)
                loss_mask = tok_valid
            # Codebook 0 carries the semantic content that ASR can read;
            # the residual books only refine timbre. Up-weighting cb0 stops
            # the loss from being dominated by seven near-unpredictable books.
            if self.cb0_loss_weight != 1.0:
                w = torch.ones(n_cb, device=pred.device, dtype=pred.dtype)
                w[0] = self.cb0_loss_weight
                tok_w = w.repeat(bsz * n_frames).to(pred.dtype)
                code_loss = F.cross_entropy(
                    pred[loss_mask], target[loss_mask],
                    weight=None, reduction="none",
                )
                code_loss = (code_loss * tok_w[loss_mask]).sum() / loss_mask.sum().clamp(min=1)
            else:
                code_loss = F.cross_entropy(pred[loss_mask], target[loss_mask])
            # Stop head reads the last codebook position of each frame.
            frame_h = out.reshape(bsz, n_frames, n_cb, -1)[:, :, -1]
            stop_logits = self.stop_head(frame_h).squeeze(-1)
        else:
            h = talker_out[:, audio_start:audio_start + n_frames]
            if audio_codes_mask is None:
                valid = torch.ones(bsz, n_frames, device=seq.device, dtype=torch.bool)
            else:
                valid = audio_codes_mask.bool()
            if self.codec_depth:
                # v7 depth transformer: one frame state -> K codebooks,
                # each conditioned on the codebooks before it.
                n_cb = self.config.codec_num_codebooks
                ref_mem = self._ref_memory(prompt_codes, h.dtype) if prompt_codes is not None else None
                ref_pad = None
                if ref_mem is not None and prompt_mask is not None:
                    ref_pad = prompt_mask[:, :ref_mem.shape[1]]
                per_cb = self._depth_logits(h, audio_codes, ref=ref_mem, ref_mask=ref_pad)   # K x [B,T,V]
                code_loss = h.new_zeros(())
                for i in range(n_cb):
                    lg = per_cb[i][valid]
                    tg = audio_codes[:, :, i][valid]
                    wi = self.cb0_loss_weight if i == 0 else 1.0
                    code_loss = code_loss + wi * F.cross_entropy(lg, tg)
                # Normalise by the *sum of weights*, not by the codebook count.
                # v13 divided by n_cb=8 while cb0 carried weight 2.0, so cb0
                # (the only book that needs the text) contributed just 22% of
                # the gradient; measured text gap collapsed from +0.75 (4
                # books) to +0.06 (8 books) and free-running output became
                # babble. Dividing by sum(w) keeps the loss scale unchanged
                # while preserving the intended per-book emphasis.
                code_loss = code_loss / (n_cb - 1 + self.cb0_loss_weight)
            else:
                logits = self.codebook_head(h)
                code_loss = F.cross_entropy(
                    logits[valid].reshape(-1, logits.shape[-1]),
                    audio_codes[valid].reshape(-1),
                )
            stop_logits = self.stop_head(h).squeeze(-1)

        if audio_codes_mask is None:
            valid = torch.ones(bsz, n_frames, device=seq.device, dtype=torch.bool)
        else:
            valid = audio_codes_mask.bool()
        lengths = valid.long().sum(dim=1).clamp(min=1)
        stop_target = torch.zeros_like(stop_logits)
        rows = torch.arange(bsz, device=seq.device)
        stop_target[rows, lengths - 1] = 1.0
        stop_loss = F.binary_cross_entropy_with_logits(
            stop_logits, stop_target, reduction="mean",
        )
        audio_loss = code_loss + 0.2 * stop_loss
        return audio_loss, {"audio": code_loss.detach(),
                            "stop": stop_loss.detach()}

    def _talker_forward_cached(self, x: torch.Tensor, caches: list):
        """Incremental TransformerEncoder forward matching norm_first layers.

        caches is a list with one ``(k, v)`` tuple per Talker layer. Each call
        appends the new token's keys/values and attends only to the cached
        prefix, so decoding is O(T) instead of re-running the whole prefix.

        """
        bsz, qlen, _ = x.shape
        for i, layer in enumerate(self.talker.layers):
            attn = layer.self_attn
            n_heads = attn.num_heads
            head_dim = int(attn.head_dim)

            h = layer.norm1(x) if layer.norm_first else x
            qkv = F.linear(h, attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(bsz, qlen, n_heads, head_dim).transpose(1, 2)
            k = k.view(bsz, qlen, n_heads, head_dim).transpose(1, 2)
            v = v.view(bsz, qlen, n_heads, head_dim).transpose(1, 2)
            if i < len(caches):
                pk, pv = caches[i]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
                caches[i] = (k, v)
            else:
                caches.append((k, v))

            scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
            past = k.shape[2] - qlen
            if qlen > 1:
                # Positions may attend to themselves and everything before.
                qpos = torch.arange(past, past + qlen, device=x.device).view(-1, 1)
                kpos = torch.arange(k.shape[2], device=x.device).view(1, -1)
                scores = scores.masked_fill(qpos < kpos, float("-inf"))
            attn_w = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(attn_w, v)
            out = out.transpose(1, 2).contiguous().view(bsz, qlen, n_heads * head_dim)
            out = attn.out_proj(out)
            x = x + layer.dropout1(out)
            if not layer.norm_first:
                x = layer.norm1(x)

            h = layer.norm2(x) if layer.norm_first else x
            h = layer.linear1(h)
            h = layer.activation(h)
            h = layer.dropout1(h)
            h = layer.linear2(h)
            x = x + layer.dropout2(h)
            if not layer.norm_first:
                x = layer.norm2(x)
        return x

    @torch.no_grad()
    def generate_speech_codes(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        speaker_ids: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
        audio_input_mask: Optional[torch.Tensor] = None,
        max_new_frames: int = 512,
        temperature: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        use_kv_cache: bool = True,
        prompt_codes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Text-conditioned autoregressive Mimi code generation.

        ``prompt_codes`` is a [B, P, K] reference clip from the target speaker.
        It is embedded as in-context context before the text prefix, which is
        how the residual codebooks learn timbre (see the v6 notes in
        ``forward_tts``). Without it the model still works, but residual
        quality is limited by what a 256-d speaker vector can express.
        """
        if attention_mask is None:
            attention_mask = torch.ones(
                input_ids.shape[0], input_ids.shape[1],
                device=input_ids.device, dtype=torch.long,
            )
        if attention_mask.shape[1] != input_ids.shape[1]:
            raise ValueError("attention_mask must match input_ids length")
        lengths = attention_mask.long().sum(dim=1)
        if int(lengths.min().item()) <= 0:
            raise ValueError("at least one text token is required")
        # Keep per-sample padded tokens masked instead of slicing to the
        # shortest row; slicing would change the text condition itself.
        text_mask = attention_mask.bool()
        prefix = self._encode_text_prefix(input_ids, text_mask)
        bsz = input_ids.shape[0]
        device = input_ids.device
        voice = self._speaker_vector(speaker_ids, bsz, device, prefix.dtype)
        voice_tok = voice[:, None, :]
        start = self.codec_start.expand(bsz, -1, -1).to(prefix.dtype) + voice_tok
        text_vec = self._text_summary(prefix, text_mask)
        # v14 CRITICAL FIX (measured): training resamples the text prefix onto
        # the *real* number of codec frames of each clip (mean 44.5 frames for
        # an 11.6-char AISHELL-3 sentence, i.e. ~4.0 frames per text token).
        # Generation used to resample onto the fixed max_new_frames=96, so at
        # inference every text token was stretched over ~8 frames instead of
        # ~4. That is a hard train/inference mismatch: the Talker never saw
        # the alignment it was asked to use, which is why teacher-forced cb0
        # stayed near 6% and free-running audio babbled.
        n_text_tok = attention_mask.bool().sum(dim=1).clamp(min=1)
        # Measured on 2,000 AISHELL-3 train clips (tokenizer tokens, not
        # characters): mean 6.53, median 6.25, p10 4.60, p90 8.71.
        frames_per_tok = float(getattr(self.config, "frames_per_text_token", 6.5))
        est_frames = (n_text_tok.float() * frames_per_tok).round().long()
        est_frames = est_frames.clamp(min=8, max=max_new_frames)
        if self.text_align:
            # One resample length per batch row; rows in a batch share the
            # padded text length, so use the per-row token count.
            ft_rows = []
            for i in range(input_ids.shape[0]):
                L = int(est_frames[i].item())
                ft_rows.append(self._resample_time(prefix[i:i + 1], L, text_mask[i:i + 1]))
            frame_text = torch.cat(ft_rows, dim=0)
        else:
            frame_text = None
        prompt_tokens, prompt_boundary = self._prompt_span(prompt_codes, voice_tok)
        prompt_len = 0 if prompt_tokens is None else prompt_tokens.shape[1] + 1
        depth_ref = self._ref_memory(prompt_codes, prefix.dtype)
        if self.talker_serialized:
            # v20 generation uses the exact serialized layout of training:
            #   [voice][text_0..L-1][task][f_0..f_{t-1}]
            # Hidden[task] predicts f_0; hidden[f_t] predicts f_{t+1}; the
            # stop head reads the same hidden state that would predict the
            # next frame, so EOS is decided by the model, not a length guess.
            task = self.task_token.expand(bsz, -1, -1).to(prefix.dtype) + voice_tok
            head = self._add_pos(torch.cat([voice_tok, prefix, task], dim=1))
            frames_out = []
            stopped = torch.zeros(bsz, dtype=torch.bool, device=device)
            for step in range(max_new_frames):
                if step == 0:
                    cur_seq = head
                else:
                    hist = torch.stack(frames_out, dim=1)          # [B, step, K]
                    hist_emb = self._embed_codes(hist) + voice_tok
                    hist_emb = self._add_pos(hist_emb, start=head.shape[1])
                    cur_seq = torch.cat([head, hist_emb], dim=1)
                total_len = cur_seq.shape[1]
                causal = torch.triu(
                    torch.ones(total_len, total_len, device=device, dtype=torch.bool),
                    diagonal=1,
                )
                hh = self.talker(cur_seq, mask=causal)
                feat = hh[:, -1, :]
                if self.cross_cond is not None:
                    feat = self._cross_condition(feat[:, None, :], prefix, text_mask)[:, 0]
                if step > 0:
                    p_stop = torch.sigmoid(self.stop_head(feat).squeeze(-1))
                    stopped = stopped | (p_stop > 0.5)
                    if bool(stopped.all()):
                        break
                nxt = self._sample_depth(
                    feat, temperature=temperature, top_k=top_k,
                    repetition_penalty=repetition_penalty, ref=depth_ref,
                )
                frames_out.append(nxt)
            if not frames_out:
                return torch.zeros(bsz, 0, self.config.codec_num_codebooks,
                                   dtype=torch.long, device=device)
            return torch.stack(frames_out, dim=1)
        seq = torch.cat([voice_tok, prefix, start], dim=1)
        if prompt_tokens is not None:
            seq = torch.cat(
                [voice_tok, prompt_tokens, prompt_boundary, seq[:, 1:]], dim=1
            )
        seq = self._add_pos(seq)
        if text_vec is not None:
            audio_from = 1 + prompt_len + prefix.shape[1]
            seq = torch.cat(
                [seq[:, :audio_from], seq[:, audio_from:] + text_vec[:, None, :]],
                dim=1,
            )
        if frame_text is not None:
            # `start` is the last position of `seq` and predicts flat token 0.
            seq = torch.cat(
                [seq[:, :-1], seq[:, -1:] + frame_text[:, :1, :]], dim=1
            )
        caches = []
        generated = []
        stopped = torch.zeros(bsz, dtype=torch.bool, device=device)
        stop_threshold = 0.5
        # Per-row minimum before the stop head is allowed to fire. The model
        # was emitting 8-frame clips (~2 syllables) regardless of text length;
        # requiring the duration estimate first keeps the stop head from
        # truncating an utterance mid-sentence.
        min_new_frames = int(est_frames.min().item()) if bsz else 8
        n_cb = self.config.codec_num_codebooks

        if self.codec_interleave and not self.codec_depth:
            frames = []
            cur = []
            frame_idx = 0
            step = 0
            total_steps = max_new_frames * n_cb
            while step < total_steps:
                if use_kv_cache:
                    if step == 0:
                        h = self._talker_forward_cached(seq, caches)
                    else:
                        prev_code = generated[-1]
                        prev_k = (step - 1) % n_cb
                        last = self.code_embedding(
                            prev_code + prev_k * self.config.codec_codebook_size
                        )[:, None, :] + voice_tok
                        past = caches[0][0].shape[2] if caches else 0
                        last = self._add_pos(last, start=past)
                        if text_vec is not None:
                            last = last + text_vec[:, None, :]
                        if self.text_align:
                            # `last` holds flat token step-1 and predicts
                            # flat token step, so attach that target frame.
                            idx = min(step // n_cb, max_new_frames - 1)
                            last = last + frame_text[:, idx:idx + 1, :]
                        h = self._talker_forward_cached(last, caches)
                else:
                    if step == 0:
                        full = seq
                    else:
                        flat_prev = []
                        for gi, gc in enumerate(generated):
                            off = (gi % n_cb) * self.config.codec_codebook_size
                            flat_prev.append(self.code_embedding(gc + off))
                        flat_prev = torch.stack(flat_prev, dim=1) + voice_tok
                        base = seq.shape[1]
                        flat_prev = self._add_pos(flat_prev, start=base)
                        if text_vec is not None:
                            flat_prev = flat_prev + text_vec[:, None, :]
                        if frame_text is not None:
                            idx = (torch.arange(len(generated), device=device) + 1) // n_cb
                            idx = idx.clamp(max=max_new_frames - 1)
                            flat_prev = flat_prev + frame_text[:, idx, :]
                        full = torch.cat([seq, flat_prev], dim=1)
                    t = full.shape[1]
                    causal = torch.triu(
                        torch.ones(t, t, device=device, dtype=torch.bool), diagonal=1
                    )
                    h = self.talker(full, mask=causal)

                if self.cross_cond is not None:
                    h = self._cross_condition(h, prefix, text_mask)
                logits = self.flat_head(h[:, -1, :])
                if repetition_penalty and repetition_penalty != 1.0 and generated:
                    # Penalise already-seen codes at the CURRENT codebook
                    # position only. Using the whole flattened history would
                    # penalise valid q0 values because q1 happens to share the
                    # same token id, and vice versa.
                    k_cur = (step) % n_cb
                    past_codes = torch.stack(generated, dim=1)
                    for bi in range(bsz):
                        seen = torch.unique(past_codes[bi, k_cur::n_cb])
                        logits[bi, seen] /= repetition_penalty
                if temperature and temperature != 1.0:
                    logits = logits / temperature
                if top_k and top_k > 0:
                    vals, idxs = torch.topk(logits, top_k, dim=-1)
                    filtered = torch.full_like(logits, float("-inf"))
                    filtered.scatter_(-1, idxs, vals)
                    logits = filtered
                probs = torch.softmax(logits.float(), dim=-1)
                nxt = torch.multinomial(probs, 1)[:, 0]
                generated.append(nxt)
                cur.append(nxt)
                step += 1
                if len(cur) == n_cb:
                    frames.append(torch.stack(cur, dim=1))
                    cur = []
                    frame_idx += 1
                    if frame_idx >= min_new_frames:
                        p_stop = torch.sigmoid(self.stop_head(h[:, -1, :]).squeeze(-1))
                        stopped = stopped | (p_stop >= stop_threshold)
                        if bool(stopped.all()):
                            break
                    if frame_idx >= max_new_frames:
                        break
            if not frames:
                return torch.zeros(bsz, 0, n_cb, dtype=torch.long, device=device)
            return torch.stack(frames, dim=1)

        for step in range(max_new_frames):
            # v7 inference fix: training attaches frame_text[t] to the
            # position that predicts frame t. The depth path originally
            # omitted this for every step after the first frame, so the
            # Talker saw a different input distribution at generation time.
            # That is exactly the kind of train/inference mismatch that
            # leaves teacher-forced accuracy non-zero while free-running
            # synthesis is unintelligible.
            ft = None
            if frame_text is not None:
                idx = min(step, frame_text.shape[1] - 1)
                ft = frame_text[:, idx:idx + 1, :]
            if use_kv_cache:
                if step == 0:
                    first = seq
                    if ft is not None:
                        first = torch.cat([first[:, :-1], first[:, -1:] + ft], dim=1)
                    h = self._talker_forward_cached(first, caches)
                else:
                    last = self._embed_codes(generated[-1][:, None, :]) + voice_tok
                    # v14 CRITICAL FIX (measured, not guessed): training adds
                    # learned positions and the pooled text vector to *every*
                    # audio position (see forward_tts: `seq = self._add_pos(seq)`
                    # then `seq[audio:] + text_vec`). The interleaved branch
                    # below already reproduces that. This depth branch did not,
                    # so from frame 1 onward generation ran on a different
                    # input distribution than training -- exactly the kind of
                    # mismatch that leaves teacher-forced cb0 at 3.6% while
                    # free-running synthesis babbles.
                    past = caches[0][0].shape[2] if caches else 0
                    last = self._add_pos(last, start=past)
                    if text_vec is not None:
                        last = last + text_vec[:, None, :]
                    if ft is not None:
                        last = last + ft
                    h = self._talker_forward_cached(last, caches)
            else:
                if step == 0:
                    full = seq
                    if ft is not None:
                        full = torch.cat([full[:, :-1], full[:, -1:] + ft], dim=1)
                else:
                    prior = [self._embed_codes(g[:, None, :]) + voice_tok
                             for g in generated]
                    if ft is not None and prior:
                        prior[-1] = prior[-1] + ft
                    full = torch.cat([seq] + prior, dim=1)
                t = full.shape[1]
                causal = torch.triu(
                    torch.ones(t, t, device=device, dtype=torch.bool), diagonal=1
                )
                h = self.talker(full, mask=causal)

            if self.cross_cond is not None:
                h = self._cross_condition(h, prefix, text_mask)
            if self.codec_depth:
                nxt = self._sample_depth(
                    h[:, -1, :], temperature=temperature, top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    ref=depth_ref,
                )
                generated.append(nxt)
                # Duration is taken from the measured text->frame ratio, not
                # from the stop head. The stop head is trained with exactly
                # one positive per ~45 frames (2% positives), so plain BCE
                # drives it to predict 0 everywhere and it never fires --
                # which is why every clip was truncated to the 8-frame
                # minimum or ran to max_new_frames.
                reached = (step + 1) >= est_frames
                stopped = stopped | reached
                if bool(stopped.all()):
                    break
                continue
            logits = self.codebook_head(h[:, -1:, :])[:, 0]
            if repetition_penalty and repetition_penalty != 1.0 and generated:
                past_codes = torch.stack(generated, dim=1)
                for bi in range(bsz):
                    for k in range(past_codes.shape[2]):
                        seen = torch.unique(past_codes[bi, :, k])
                        logits[bi, k, seen] /= repetition_penalty
            if temperature and temperature != 1.0:
                logits = logits / temperature
            if top_k and top_k > 0:
                vals, idxs = torch.topk(logits, top_k, dim=-1)
                filtered = torch.full_like(logits, float("-inf"))
                filtered.scatter_(-1, idxs, vals)
                logits = filtered
            probs = torch.softmax(logits.float(), dim=-1)
            nxt = torch.multinomial(
                probs.reshape(-1, probs.shape[-1]), 1
            ).reshape(bsz, self.config.codec_num_codebooks)
            generated.append(nxt)
            if step + 1 >= min_new_frames:
                p_stop = torch.sigmoid(self.stop_head(h[:, -1:, :]).squeeze(-1))
                stopped = stopped | (p_stop[:, 0] >= stop_threshold)
                if bool(stopped.all()):
                    break
        if not generated:
            return torch.zeros(bsz, 0, self.config.codec_num_codebooks,
                               dtype=torch.long, device=device)
        return torch.stack(generated, dim=1)

    @torch.no_grad()
    def generate_codes(self, talker_states: torch.Tensor) -> torch.Tensor:
        return self.codebook_head(talker_states).argmax(dim=-1)
