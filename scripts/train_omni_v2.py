"""Train the Jaume Omni adapters on precomputed SenseVoice/Mimi features.

This is the NPU process. It intentionally does not import funasr, torchaudio
or Mimi: all audio work happens in scripts/prepare_omni_features.py, so a
broken CPU audio ABI cannot take down a multi-hour training run.

The manifest is one JSONL record per sample. A separate validation manifest
may be supplied; validation is speaker-disjoint at the dataset-build step.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from jaume.device import resolve_device, describe, seed_all
from jaume.omni.config import OmniConfig
from jaume.omni.data import OmniFeatureDataset, collate_omni
from jaume.omni.model import JaumeOmniModel

LOG = "[omni]"


def _to_cpu(value):
    """Recursively copy tensors to CPU for portable checkpoints."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(v) for v in value)
    return value


def _checkpoint_state(path: str) -> dict:
    return torch.load(
        os.path.join(path, "omni_trainable.pt"),
        map_location="cpu",
        weights_only=True,
    )


def save_checkpoint(model: JaumeOmniModel, optimizer, path: str, step: int,
                    metrics: dict | None = None,
                    speaker_to_id: dict | None = None) -> None:
    """Save every trainable parameter plus optimizer state.

    The frozen 2B backbone is referenced by config.thinker_path, so this stays
    much smaller than duplicating the full base model. Saving all trainable
    parameters is mandatory: adapter-only checkpoints silently lose the
    unfrozen Thinker layers.
    """
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
        json.dump(model.config.to_dict(), f, indent=2, ensure_ascii=False)
    if metrics is not None:
        with open(os.path.join(path, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
    # Speaker ids are part of the checkpoint contract: rebuilding this map
    # from a different manifest or file ordering would silently select the
    # wrong voice at inference time.
    if speaker_to_id:
        with open(os.path.join(path, "speaker_vocab.json"), "w", encoding="utf-8") as f:
            json.dump(speaker_to_id, f, ensure_ascii=False, indent=2, sort_keys=True)
    trainable = {
        name: p.detach().cpu()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    state = {
        "format_version": 2,
        "step": step,
        "trainable": trainable,
        "optimizer": _to_cpu(optimizer.state_dict()) if optimizer is not None else None,
    }
    torch.save(state, os.path.join(path, "omni_trainable.pt"))


def load_checkpoint(model: JaumeOmniModel, path: str) -> dict:
    """Restore trainable parameters and return raw state."""
    state = _checkpoint_state(path)
    if "trainable" in state:
        current = {name: p for name, p in model.named_parameters() if p.requires_grad}
        all_params = dict(model.named_parameters())
        missing = sorted(set(current) - set(state["trainable"]))
        unexpected = sorted(set(state["trainable"]) - set(current))
        # Newly added conditioning parameters (e.g. speaker embedding) may be
        # absent from an older checkpoint. Keep their fresh initialization.
        # Conditioning modules added after a checkpoint was produced keep
        # their fresh initialisation; they are additive, not a topology change.
        fresh_prefixes = (
            "speaker_", "pos_embedding.", "text_summary_proj.", "null_code",
            "pos_gate", "text_gate", "align_gate", "cross_cond.",
            "prompt_boundary", "depth.", "task_token",
        )
        allowed_missing = {
            n for n in missing if n.startswith(fresh_prefixes)
        }
        hard_missing = [n for n in missing if n not in allowed_missing]
        # Going from partially unfrozen to fully frozen Thinker is legitimate:
        # those tensors still exist in the model, they are just no longer
        # trainable. They must not be silently dropped if the topology differs.
        frozen_extra = [
            n for n in unexpected if n in all_params and not all_params[n].requires_grad
        ]
        # v7 switches the output topology (flat interleave -> depth
        # transformer) and may shrink 8 codebooks to 4. Old output heads are
        # then legitimately absent; they are re-initialised from scratch.
        retired_prefixes = ("flat_head.", "codebook_head.")
        if getattr(model.config, "talker_serialized", False):
            # v20 replaces the gated additive conditioning paths with a single
            # causal sequence. Their parameters are intentionally retired when
            # warm-starting from a v18/v19 checkpoint.
            retired_prefixes = retired_prefixes + (
                "cross_cond.", "text_summary_proj.", "text_gate",
                "align_gate", "null_code", "codec_start.",
            )
        retired = [
            n for n in unexpected
            if n.startswith(retired_prefixes)
            or any(n == p.rstrip(".") for p in retired_prefixes)
        ]
        hard_unexpected = [
            n for n in unexpected if n not in frozen_extra and n not in retired
        ]
        if retired:
            print(
                f"{LOG} dropping {len(retired)} retired output head tensors "
                f"(topology changed)", flush=True,
            )
        if hard_missing or hard_unexpected:
            raise RuntimeError(
                f"checkpoint parameter mismatch: missing={hard_missing[:5]} "
                f"unexpected={hard_unexpected[:5]}"
            )
        if frozen_extra:
            print(
                f"{LOG} ignoring {len(frozen_extra)} previously-trainable tensors "
                "that are now frozen", flush=True,
            )
        with torch.no_grad():
            for name, tensor in state["trainable"].items():
                if name not in current:
                    continue
                if tuple(tensor.shape) != tuple(current[name].shape):
                    print(
                        f"{LOG} shape mismatch, re-initialising {name}: "
                        f"{tuple(tensor.shape)} -> {tuple(current[name].shape)}",
                        flush=True,
                    )
                    continue
                current[name].copy_(tensor.to(current[name].device))
        if allowed_missing:
            print(f"{LOG} initialized new parameters: {sorted(allowed_missing)}", flush=True)
    else:
        # Legacy adapter-only checkpoint. It cannot restore Thinker layers.
        model.audio_projector.load_state_dict(state["audio_projector"])
        model.bridge.load_state_dict(state["bridge"])
        model.codec_start.data.copy_(state["codec_start"])
        model.talker.load_state_dict(state["talker"])
        model.codebook_head.load_state_dict(state["codebook_head"])
        print(
            f"{LOG} warning: legacy adapter-only checkpoint; "
            "Thinker layers not restored",
            flush=True,
        )
    return state


def make_loader(ds, batch_size: int, audio_dim: int, shuffle: bool,
                num_workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs = {}
    if num_workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda b: collate_omni(b, audio_dim=audio_dim),
        generator=generator if shuffle else None,
        **kwargs,
    )


@torch.no_grad()
def validate(model, loader, device, max_batches: int = 0,
             val_hd: float | None = None) -> dict:
    model.eval()
    # v18: eval-mode validation otherwise measures the "copy previous frame"
    # shortcut, because history dropout only fires in training. Setting
    # force_hist_drop makes the val curve track the text-only regime that
    # generation actually runs in.
    prev_force = getattr(model, "force_hist_drop", None)
    if val_hd is not None:
        model.force_hist_drop = float(val_hd)
    total = text = audio = 0.0
    n = 0
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[~batch["text_mask"]] = -100
        attention = batch["text_mask"].long()
        loss, parts = model(
            input_ids=batch["input_ids"],
            audio_features=batch["audio_features"],
            attention_mask=attention,
            audio_input_mask=batch["audio_input_mask"],
            text_labels=labels,
            text_segment_len=batch["input_ids"].shape[1],
            audio_codes=batch["audio_codes"],
            audio_codes_mask=batch["audio_codes_mask"],
            speaker_ids=batch.get("speaker_ids"),
            prompt_codes=batch.get("prompt_codes"),
            prompt_mask=batch.get("prompt_mask"),
        )
        total += float(loss.detach())
        text += float(parts.get("text", torch.tensor(0.0)))
        audio += float(parts["audio"])
        n += 1
    if val_hd is not None:
        model.force_hist_drop = prev_force
    model.train()
    denom = max(n, 1)
    return {
        "val_loss": total / denom,
        "val_text": text / denom,
        "val_audio": audio / denom,
        "val_batches": n,
    }



UNK_SPEAKER = "<unk>"


def _speaker_vocab(manifest_paths):
    # Build from TRAIN manifests only. A held-out speaker must never get its
    # own randomly-initialised embedding: that tensor never sees a gradient, so
    # evaluating with it measures noise instead of generalisation. Unknown
    # speakers go to a dedicated <unk> slot (index 0).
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
    vocab = {s: i + 1 for i, s in enumerate(sorted(spk))}
    vocab[UNK_SPEAKER] = 0
    return vocab

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--val-manifest", default="")
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-text-length", type=int, default=128)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-batches", type=int, default=0)
    ap.add_argument("--early-stop-patience", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--speaker-dropout", type=float, default=0.1, help="probability of routing a batch to the unknown voice")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--val-hd", type=float, default=None,
                    help="history dropout to force during validation; use 1.0 "
                         "to measure the text-only regime generation faces")
    ap.add_argument("--hd-final", type=float, default=None,
                    help="ramp history_dropout from its config value to this "
                         "value over the first --hd-ramp-steps steps")
    ap.add_argument("--hd-ramp-steps", type=int, default=1500)
    ap.add_argument("--reset-step", action="store_true",
                    help="warm-start weights but restart the step counter, LR "
                         "schedule and history-dropout curriculum from 0")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = OmniConfig.from_dict(json.load(f))
    device = resolve_device(args.device)
    seed_all(device, 1234)
    print(f"{LOG} device={device} ({describe(device)})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        config.thinker_path, trust_remote_code=True
    )
    speaker_to_id = _speaker_vocab([args.manifest])
    if speaker_to_id and config.speaker_num == 0:
        config.speaker_num = len(speaker_to_id)
    speaker_prompts = {}
    if getattr(config, "voice_prompt", False):
        from jaume.omni.voice_prompt import build_speaker_prompts
        speaker_prompts = build_speaker_prompts(
            args.manifest,
            max_frames=int(getattr(config, "prompt_frames", 48)),
            num_codebooks=config.codec_num_codebooks,
        )
        print(f"{LOG} voice prompts: {len(speaker_prompts)} speakers", flush=True)
    ds_kwargs = dict(
        text_tokenizer=tokenizer,
        max_text_length=args.max_text_length,
        audio_dim=config.audio_hidden_size,
        num_codebooks=config.codec_num_codebooks,
        speaker_to_id=speaker_to_id,
        speaker_prompts=speaker_prompts,
    )
    ds = OmniFeatureDataset(args.manifest, **ds_kwargs)
    if args.val_manifest:
        # Validation speakers are disjoint from training. Build a separate
        # prompt table from the *validation* manifest so the v9 reference
        # cross-attention is actually exercised during evaluation.
        # Otherwise every val row has prompt_codes=None and val_loss
        # measures a different (much harder) task than training.
        val_prompts = dict(speaker_prompts)
        if getattr(config, "voice_prompt", False):
            from jaume.omni.voice_prompt import build_speaker_prompts
            val_prompts.update(build_speaker_prompts(
                args.val_manifest,
                max_frames=int(getattr(config, "prompt_frames", 48)),
                num_codebooks=config.codec_num_codebooks,
            ))
        val_kwargs = dict(ds_kwargs)
        val_kwargs["speaker_prompts"] = val_prompts
        val_ds = OmniFeatureDataset(args.val_manifest, **val_kwargs)
    else:
        val_ds = None
    print(
        f"{LOG} train_samples={len(ds)} val_samples={len(val_ds) if val_ds else 0}",
        flush=True,
    )

    model = JaumeOmniModel(config, load_thinker=True).to(device)
    model.train()
    resume_state = None
    if args.resume:
        resume_state = load_checkpoint(model, args.resume)
        step0 = int(resume_state.get("step", 0))
        if args.reset_step:
            print(f"{LOG} warm start from step {step0}; resetting step to 0", flush=True)
            step0 = 0
        else:
            print(f"{LOG} resumed at step {step0}", flush=True)
    else:
        step0 = 0

    trainable = model.trainable_parameters()
    _name_by_id = {id(p): n for n, p in model.named_parameters()}
    _train_names = [_name_by_id.get(id(p), "?") for p in trainable]
    adapter = (
        list(model.audio_projector.parameters())
        + list(model.bridge.parameters())
        + list(model.talker.parameters())
        + list(model.codebook_head.parameters())
    )
    if getattr(model, "flat_head", None) is not None:
        adapter += list(model.flat_head.parameters())
    n_adapter = sum(p.numel() for p in adapter)
    n_thinker = sum(
        p.numel() for p in model.thinker.parameters() if p.requires_grad
    )
    print(
        f"{LOG} trainable_total={(n_adapter+n_thinker)/1e6:.2f}M "
        f"adapter={n_adapter/1e6:.2f}M "
        f"thinker_unfrozen={n_thinker/1e6:.2f}M",
        flush=True,
    )

    opt = torch.optim.AdamW(
        trainable, lr=args.lr, weight_decay=args.weight_decay
    )
    # When warm-starting (--reset-step) we deliberately discard the saved
    # optimizer state: it carries the *old* run's param-group hyper-params
    # including `initial_lr`, which LambdaLR reads in preference to `lr`.
    # That silently defeated --lr twice (v14 NaN at lr=8e-5, v14b/v14c
    # ignoring --lr 4e-5). Fresh AdamW moments are fine for a warm start.
    if args.reset_step:
        print(f"{LOG} reset-step: optimizer state discarded (fresh AdamW)", flush=True)
        resume_state = dict(resume_state or {})
        resume_state["optimizer"] = None
    if resume_state is not None and resume_state.get("optimizer") is not None:
        try:
            opt.load_state_dict(resume_state["optimizer"])
        except ValueError as exc:
            # Adding trainable conditioning parameters changes the optimizer
            # parameter groups. We keep the model weights and start a fresh
            # optimizer state rather than silently discarding either.
            print(f"{LOG} optimizer state incompatible, reinitialized: {exc}", flush=True)
        # CRITICAL: optimizer.load_state_dict() restores the *saved* param
        # group hyper-parameters, silently overriding --lr/--weight-decay.
        # v14 warm-started from a run saved at lr=8e-5 while asking for 4e-5,
        # trained at 8e-5 anyway and produced a NaN at step 300.
        for g in opt.param_groups:
            g["lr"] = args.lr
            g["weight_decay"] = args.weight_decay
            g.pop("initial_lr", None)
        print(f"{LOG} optimizer lr forced to {args.lr:.2e} "
              f"(wd={args.weight_decay})", flush=True)

    train_loader = make_loader(
        ds, args.batch_size, config.audio_hidden_size, True,
        args.num_workers, seed=1234,
    )
    val_loader = make_loader(
        val_ds, args.batch_size, config.audio_hidden_size, False,
        args.num_workers, seed=1234,
    ) if val_ds is not None else None

    steps_per_epoch = max(1, len(train_loader) // max(args.grad_accum, 1))
    total_steps = args.max_steps or (args.epochs * steps_per_epoch)
    min_ratio = min(max(args.min_lr_ratio, 0.0), 1.0)

    def lr_lambda(step: int) -> float:
        if args.warmup_steps > 0 and step < args.warmup_steps:
            return max(1e-8, step / args.warmup_steps)
        denom = max(1, total_steps - args.warmup_steps)
        progress = min(1.0, max(0.0, (step - args.warmup_steps) / denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if step0:
        scheduler.last_epoch = step0

    hd_start = float(getattr(config, "history_dropout", 0.0))
    hd_final = args.hd_final if args.hd_final is not None else hd_start

    def set_hd(s: int) -> float:
        """History-dropout curriculum.

        v13 measured text gap +0.06 nats: with 8 codebooks the Talker can
        predict 7 of them from the current frame alone, so the text signal is
        diluted to noise. Ramping history dropout to a high value removes the
        cross-frame shortcut progressively, forcing the text prefix to carry
        the semantic content.
        """
        if hd_final == hd_start or args.hd_ramp_steps <= 0:
            v = hd_final
        else:
            p = min(1.0, max(0.0, (s - step0) / args.hd_ramp_steps))
            v = hd_start + (hd_final - hd_start) * p
        config.history_dropout = v
        model.history_dropout = v
        if v > 0 and model.null_code is None:
            import torch.nn as nn
            model.null_code = nn.Parameter(
                torch.zeros(1, 1, config.talker_hidden_size, device=device)
            )
        return v

    step = step0
    accum = 0
    t0 = time.time()
    running = {"loss": 0.0, "text": 0.0, "audio": 0.0}
    n_log = 0
    best_val = float("inf")
    bad_evals = 0
    skipped = 0
    stop = False
    os.makedirs(args.output, exist_ok=True)

    for epoch in range(args.epochs):
        for batch in train_loader:
            set_hd(step)
            batch = {k: v.to(device) for k, v in batch.items()}
            input_ids = batch["input_ids"]
            labels = input_ids.clone()
            labels[~batch["text_mask"]] = -100
            attention = batch["text_mask"].long()
            # Speaker dropout: with probability --speaker-dropout the whole
            # batch is routed to the unknown-voice slot so index 0 learns an
            # average voice usable for unseen speakers. Without this the slot is
            # initialised but never trained, and held-out speakers get noise.
            speaker_ids = batch.get("speaker_ids")
            if (
                speaker_ids is not None
                and args.speaker_dropout > 0
                and torch.rand(1).item() < args.speaker_dropout
            ):
                speaker_ids = torch.zeros_like(speaker_ids)
            total, losses = model(
                input_ids=input_ids,
                audio_features=batch["audio_features"],
                attention_mask=attention,
                audio_input_mask=batch["audio_input_mask"],
                text_labels=labels,
                text_segment_len=input_ids.shape[1],
                audio_codes=batch["audio_codes"],
                audio_codes_mask=batch["audio_codes_mask"],
                speaker_ids=speaker_ids,
                prompt_codes=batch.get("prompt_codes"),
                prompt_mask=batch.get("prompt_mask"),
            )
            # v14: bf16 training at lr>=8e-5 produced a NaN at step 300.
            # Guard every micro-batch so one bad batch cannot poison the
            # weights, and skip the update instead of silently diverging.
            if not torch.isfinite(total):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                accum = 0
                print(f"{LOG} step={step} non-finite loss, batch skipped "
                      f"(total_skipped={skipped})", flush=True)
                continue
            (total / args.grad_accum).backward()
            accum += 1
            running["loss"] += float(total.detach())
            running["text"] += float(losses.get("text", torch.tensor(0.0)))
            running["audio"] += float(losses.get("audio", torch.tensor(0.0)))
            n_log += 1

            if accum == args.grad_accum:
                gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if not torch.isfinite(gnorm):
                    skipped += 1
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    print(f"{LOG} step={step} non-finite grad norm, update "
                          f"skipped (total_skipped={skipped})", flush=True)
                    continue
                # Snapshot the weights so a step that overflows bf16 can be
                # rolled back. v14d lost 139 steps to a silent weight
                # corruption: the loss was finite, clip_grad_norm_ returned a
                # finite norm, yet the AdamW update pushed
                # depth.ref_attn.in_proj_weight (already at |w|~104) to inf.
                # Every later batch then produced NaN and the run was dead.
                before = {n: float(p.detach().float().abs().max()) for n, p in zip(_train_names, trainable)}
                backup = [p.detach().clone() for p in trainable]
                opt.step()
                with torch.no_grad():
                    offenders = []
                    for n, p in zip(_train_names, trainable):
                        if (not torch.isfinite(p).all()) or (p.abs().max() > 200):
                            offenders.append(
                                f"{n}[max={float(p.abs().max().float()):.3e}]"
                            )
                    bad = bool(offenders)
                    if bad and skipped < 3:
                        grad_info = {n: (None if p.grad is None else float(p.grad.detach().float().abs().max()))
                                     for n, p in zip(_train_names, trainable) if n in
                                     {o.split("[")[0] for o in offenders}}
                        lr_now = opt.param_groups[0]["lr"]
                        print(f"{LOG} overflow offenders: {offenders} lr={lr_now:.2e} "
                              f"before={ {k: before[k] for k in grad_info} } "
                              f"grad={grad_info}", flush=True)
                if bad:
                    with torch.no_grad():
                        for p, b in zip(trainable, backup):
                            p.copy_(b)
                    # Restoring the weights alone is NOT enough: AdamW keeps
                    # per-parameter exp_avg / exp_avg_sq. Once a step produces
                    # a non-finite update, those moments are poisoned and every
                    # subsequent step stays NaN no matter how the weights are
                    # rolled back (measured: v15f looped on bridge.net.0.weight
                    # from step 51 forever). Dropping the moments costs a few
                    # steps of momentum but keeps the run alive.
                    opt.state.clear()
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    skipped += 1
                    print(f"{LOG} step={step} weights overflowed, update rolled "
                          f"back (total_skipped={skipped})", flush=True)
                    del backup
                    continue
                del backup
                opt.zero_grad(set_to_none=True)
                scheduler.step()
                accum = 0
                step += 1

                if step % args.log_every == 0:
                    dt = max(time.time() - t0, 1e-6)
                    msg = (
                        f"{LOG} step={step} "
                        f"loss={running['loss']/n_log:.4f} "
                        f"text={running['text']/n_log:.4f} "
                        f"audio={running['audio']/n_log:.4f} "
                        f"lr={opt.param_groups[0]['lr']:.2e} "
                        f"samples/s={n_log/dt:.2f}"
                    )
                    if device == "npu":
                        msg += (
                            f" peak="
                            f"{torch.npu.max_memory_allocated()/2**30:.2f}GiB"
                        )
                    print(msg, flush=True)
                    running = {"loss": 0.0, "text": 0.0, "audio": 0.0}
                    n_log = 0
                    t0 = time.time()

                if (
                    val_loader is not None
                    and args.val_every
                    and step % args.val_every == 0
                ):
                    metrics = validate(
                        model, val_loader, device, args.val_batches,
                        val_hd=args.val_hd
                    )
                    metrics.update(step=step, epoch=epoch)
                    print(
                        f"{LOG} eval step={step} "
                        f"loss={metrics['val_loss']:.4f} "
                        f"text={metrics['val_text']:.4f} "
                        f"audio={metrics['val_audio']:.4f} "
                        f"batches={metrics['val_batches']}",
                        flush=True,
                    )
                    if metrics["val_loss"] < best_val:
                        best_val = metrics["val_loss"]
                        bad_evals = 0
                        save_checkpoint(
                            model, opt,
                            os.path.join(args.output, "best"), step, metrics,
                            speaker_to_id=speaker_to_id,
                        )
                        print(
                            f"{LOG} best checkpoint updated step={step} "
                            f"val_loss={best_val:.4f}",
                            flush=True,
                        )
                    else:
                        bad_evals += 1
                        print(
                            f"{LOG} no improvement {bad_evals}/"
                            f"{args.early_stop_patience}",
                            flush=True,
                        )
                        if (
                            args.early_stop_patience
                            and bad_evals >= args.early_stop_patience
                        ):
                            print(f"{LOG} early stop at step={step}", flush=True)
                            stop = True

                if (
                    not stop
                    and args.save_every
                    and step % args.save_every == 0
                ):
                    save_checkpoint(
                        model, opt,
                        os.path.join(args.output, f"step-{step}"), step,
                        speaker_to_id=speaker_to_id,
                    )

            if stop:
                break
            if args.max_steps and step >= args.max_steps:
                stop = True
                break

        # Do not carry a partial accumulation across epoch boundaries.
        if accum:
            opt.zero_grad(set_to_none=True)
            accum = 0
        if stop:
            break

    save_checkpoint(model, opt, os.path.join(args.output, "final"), step,
                    speaker_to_id=speaker_to_id)
    print(f"{LOG} done step={step} -> {args.output}/final", flush=True)


if __name__ == "__main__":
    main()