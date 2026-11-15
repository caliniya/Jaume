---
frameworks: []
tasks:
- sentence-embedding
- image-text-to-text
- object-detection
- ocr
- text-to-speech
---
# Jaume

A model family investigating what small models can and cannot do. Each member
answers one question; several answers turned out negative, and that is the
point. One result transfers across all of them: **a representation either
contains the information a task needs or it does not, and a linear probe on
the frozen encoder answers that before any training run.**

> Weights and logs: [LightNeko/Jaume](https://modelscope.cn/models/LightNeko/Jaume)
> Chinese overview: `docs/overview.md`

## Family map

```
Jaume
├── Embedding  bidirectional 350M MoE   semantic + choice/score/noul heads
├── Memory     bidirectional 350M MoE   slot pooling / carried state      (closed)
├── TTC        causal 350M              multi-round inference            (closed)
├── Loop       causal 350M              depth by repetition              (closed)
├── Planning   causal 350M              closed-loop task success         (closed)
├── Vis        causal 350M + vision     ten visual capabilities          (stage 1-3 done)
└── Omni       causal 350M + audio      text -> speech tokens            (v20, training)
```

Members still active: **Vis** (10 capabilities, one checkpoint) and **Omni**
(v20 just finished a 5000-step run). Everything else is closed with a written
record and a paper or report.

## Jaume-Vis (most complete member)

```
image ─┬─> SigLIP2  (frozen, 224px)  -> 196 tokens ─┐
       └─> TrOCR    (frozen, 384px)  -> 577 tokens ─┴─> gate(q) ─┐
                                                                │
                     question ──────────────────────────────────┤
                                                                v
                                      Jaume-Causal 350M (top-4 unfrozen)
                                                                │
                                      answer (autoregressive decoding)
```

Two design choices carry the results:

| Choice | Why |
|---|---|
| **Two towers** | Semantics and glyphs need different encoders; a single tower is 3.5x worse at reading. |
| **Question-conditioned gate** | Mixes streams per task and keeps both raw streams as residuals. Without the gate OCR drops 0.89 -> 0.65. |

### Capabilities (one 350M checkpoint)

Evaluated after S3c: 15 epochs, 1500 OCR + 1200 vision + 2500 FUNSD samples
per epoch, batch 8, lr 4e-4 (projectors) / 4e-5 (backbone).

| Capability | Score | Metric | Test set |
|---|---|---|---|
| Semantic understanding | **0.956** | accuracy | synthetic suite, 6 families x 200 |
| Real image classification | **0.954** | accuracy | CIFAR-10 official 10k test |
| OCR localisation | **0.970** | exact string | synthetic, 4-way, 200 samples |
| OCR reading | 0.791 | exact string | synthetic, 4-char codes, 200 |
| Document field | 0.612 | exact string | synthetic invoices, 200 |
| Real document reading | 0.281 | normalised exact | FUNSD, 300 samples |
| Real document field type | 0.493 | accuracy | FUNSD, 4-way, 300 |
| Object counting | **0.910** | exact string | 1-3 objects, 500 samples |
| Object detection | 0.347 | IoU>0.3 hit rate | 1-3 objects, 8x8 grid, 500 |
| Object pointing | 0.645 | +-1 cell hit rate | 1-3 objects, 8x8 grid, 500 |

Scoring notes are in `docs/vlm-dual-tower-spec.md`. Detection and pointing use
the lenient metric declared above, because exact string match on grid digits
measures digit agreement, not localisation (0.058 / 0.109 for the same
predictions).

## Jaume-Omni (v20)

Text -> Mimi-codebook TTS talker on a frozen Qwen3-VL-2B Thinker. The v20
change is a CosyVoice-style **serialized** layout: text tokens occupy real
positions in the Talker sequence, replacing the gated additive conditioning
of v18/v19.

```
text -> Qwen3-VL-2B (frozen, first 14 layers) -> bridge -> Talker 8L d1024
                                                              |
                                            [voice][text][task][f_0..f_{T-1}]
                                                              |
                                        depth transformer -> 8 Mimi codebooks
                                                              |
                                                          Mimi decoder -> wav
```

### What v20 changed (measured)

| Metric | v18/v19 | v20 @ step 4750 |
|---|---|---|
| val audio loss | 4.905 | **3.177** |
| teacher-forced cb0 top-1 | 8.6% | **34.1%** |
| text sensitivity (loss gap, correct vs shuffled) | ~0.03 | **+0.594** |
| free-running ASR CER | ~1.00 | **0.927** |

The gap between teacher-forced accuracy and free-running CER is the current
bottleneck: the model has learned a real text -> code mapping but drifts
during autoregressive decoding. The CosyVoice-300M backend is wired in as a
production fallback (`jaume/omni/tts_backend.py`) and passes an end-to-end
ASR round-trip with CER = 0.

### Omni checkpoints on this repo

| Path | Notes |
|---|---|
| `omni-v20/omni_trainable.pt` | best @ step 4750, val 3.177 |
| `omni-v20/probes/asr_v20final.json` | free-running CER 0.927 |
| `omni-v20/probes/asr_v20-oracle.json` | oracle-length CER 0.934 |
| `omni-v20/train.log` | full training log incl. per-eval losses |
| `omni-v20/config.json`, `config-v20.json` | effective + source config |

## Results that transfer

The same probe-before-training protocol predicted every negative result
below. Full records live in `docs/`, one file per direction.

| Direction | Comparison | Result | Protocol |
|---|---|---|---|
| Loop, equal compute | C (10k, loop-4) vs A (40k, base) | **-0.99 nats** | identical wall-clock |
| Loop, two-stage derivation | loop-4 vs base at 4x compute | -0.0006 (tie) | identical tokens seen |
| Depth scan | 8L vs 16L | **all 8 task structures saturated** | identical data and steps |
| 8-digit addition | 8L vs 16L | 0.8900 vs 0.8967 | exact match, 300 test |
| SigLIP2 glyph probe | 4-way text location | 0.210 | chance = 0.250 |
| InternViT-448 glyph probe | 4-way text location | 0.209 | chance = 0.250 |
| TrOCR glyph probe | 4-way text location | **0.750** | chance = 0.250 |
| Memory JM-S vs control | SICK-R Spearman | -0.0168 | approx 3x seed SD |
| Memory JM-R carried vs static | F1 | -0.0785 | 5/5 runs negative |
| TTC oracle gap | oracle vs single-pass | 0.711 vs 0.350 | coverage 0.751 |
| Planning closed loop | fine-tuned top-1 vs beam success | 0.475 vs **0.000** | imitation-trained scorer |

### The decisive loop experiment: 8-digit addition

Loop papers cite multi-digit arithmetic as the depth task. We made it as
favourable as possible: guaranteed carries, exact-match scoring, shared
warm start, identical hyperparameters, 20000 train / 300 test.

| Depth | Best exact match | Train time |
|---|---|---|
| 8L | 0.8900 | 810 s |
| 16L | 0.8967 | 1459 s |

16L gains 0.0067 for 1.8x the time, inside seed noise. The task is saturated
at 8 layers, and the loop-depth result JSONs are archived under
`results/loop-depth/`.

### Multi-task conflict and the fix

| Setup | OCR mean | Vision mean | CIFAR |
|---|---|---|---|
| Single tower, mixed tasks | 0.650 | 0.950 | 0.958 |
| **Dual tower + question gate** | **0.887** | **0.913** | **0.954** |

Removing either the gate or the residual path reproduces the single-tower
collapse. Training OCR alone from the collapsed checkpoint recovers only
0.34; training semantics alone wipes OCR to 0.000. The conflict is
representation overwrite, not gradient noise.

## Infrastructure

| Item | Value | Method |
|---|---|---|
| Context verified | **16384** tokens | window loss flat from 1024 to 16384 |
| Safe training length | 4096 | 8192 OOMs (61 GB NPU) |
| KV cache equivalence | max diff 1e-6 | cached vs full forward |
| KV cache speedup (350M) | 1.0x | latency-bound at this size |
| 350M LM throughput | ~0.5 step/s | batch 24x2, len 192 |
| VLM epoch time | 150-280 s | 9k samples, frozen towers + top-4 |
| Omni TTS backend (CosyVoice) | RTF 53 CPU / RTF 1 NPU-targeted | 300M fallback |

The KV cache result is a correctness win and a long-context requirement, not
a speed win at 350M: attention is only ~20% of decode time there.

## Papers

| Paper | Format |
|---|---|
| Jaume-Vis: three negative results + one protocol | `docs/paper-vis/` (HTML + LaTeX) |
| Why a finite-capacity neural memory does not help | `docs/paper/` (PDF + LaTeX) |
| Depth saturation predicts when looping cannot help | `docs/paper-loop/` (HTML + LaTeX) |

## Checkpoints

| Path | Notes |
|---|---|
| `350m-mlm/` | Stage 1 MLM base (EN/ZH) |
| `350m-mlm-v2/` | Multilingual continued MLM |
| `350m-stage2/`, `350m-stage2-ml/` | Contrastive stage |
| `350m-stage3/`, `350m-stage3-ml/` | Hard negatives, STS-B 0.6223 / 0.6108 @128D |
| `350m-decision-v2/` | Decision heads: choice 99.75%, noul AUROC 0.837 |
| `350m-causal-mlm/final/` | Causal twin, used by all Vis experiments |
| `output/vision/` | vision-tok192 / vision-suite-v1 / ocr-224 heads |
| `results/loop-depth/` | all loop/plan/gate JSONs |
| `omni-v20/` | v20 best weights + probes + log |

STS scores come from a historical pipeline with train/eval overlap; treat
them as pipeline checks, not held-out results. The 700M model has not been
trained.

## Code repository

This repository contains the training and evaluation code only. Weights,
experiment logs and papers live on
[ModelScope](https://modelscope.cn/models/LightNeko/Jaume).

```
jaume/
  modeling/       bidirectional encoder + causal twin (GQA, RoPE, MoE, KV cache)
  omni/           Omni TTS talker (v20, CosyVoice-style serialized layout)
  data/           collators and dataset wrappers
  losses/         contrastive, Matryoshka, GradCache
  inference/      encode / save_pretrained
configs/          model configs (embedding, causal, omni v20)
scripts/          training, evaluation, NPU environment checks
tests/            unit tests
```
