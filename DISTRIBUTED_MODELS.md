# Distributed-Ready Replacement Models & Transfer Learning Guide

This document catalogs candidate architectures that can **replace or succeed PassGAN's current `models.py`** via **transfer learning** or **knowledge distillation** when the goal is **real multi-GPU, multi-node, or distributed training speedup**—without modifying the current repository code or breaking existing checkpoints (`pretrained`, `commonu11`, `csho10`).

---

## 1. Why the Current Model Does Not Scale Distributedly

PassGAN's existing architecture ([models.py](file:///home/user/projects/PassGAN/models.py)) is a **compact 1D ResNet WGAN-GP**:

- `LATENT_DIM = 128`, `NUM_RES_BLOCKS = 5`, `KERNEL_SIZE = 5`, default `layer_dim = 128`, `seq_length = 10–12` (~1M parameters per network).
- Default training runs **`200,000 × (10 critic + 1 generator) = 2,200,000` synchronous updates**.
- Each critic update executes **`1× Generator` + `3× Discriminator` + double backpropagation** (`tf.gradients` for the WGAN-GP penalty plus optimizer gradients).
- Because each step finishes on a modern GPU in sub-millisecond to low-millisecond time, **synchronization and PCIe/network latency dominate compute** — which is why `--device gpu` beats `--device multi-gpu`, `--device all`, `--device multi-cpu`, and LAN training in this codebase (see [README.md](file:///home/user/projects/PassGAN/README.md) and [TUNING.md](file:///home/user/projects/PassGAN/TUNING.md)).

### What a Replacement Model Needs to Scale on Multi-GPU / Distributed Hardware

1. **High arithmetic intensity** (large enough matmuls/attention/convs per step that compute hides NCCL/PCIe/network communication).
2. **Single forward + backward loss per step** (eliminate WGAN-GP's `critic_iters = 10`, `3× Discriminator`, and double backpropagation).
3. **Large effective batch sizes** (`1,024–65,536+` sequences via gradient accumulation or global batches) without GAN mode collapse.
4. **Native mixed precision (`bf16` / `fp16`), Tensor Core kernels, and modern collectives** (PyTorch `DDP` / `FSDP`, NCCL AllReduce, FlashAttention, or JAX `pmap`/`shard_map`).
5. **Exact probability output** (enables ordered highest-probability-first enumeration and clean cross-entropy convergence metrics, unlike blind GAN sampling).

---

## 2. Candidate Models Overview

| # | Architecture Family | Typical Size | Distributed Scaling | Direct Transfer from Current PassGAN? | Transfer / Pretraining Source | Enumeration / Exact Probabilities | Best Use Case |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **Byte/Char Decoder-Only Transformer** (GPT / Llama-style, e.g., PassGPT-style) | 10M–350M | **Excellent** (DDP/FSDP, `bf16`, FlashAttention) | No (distillation) | PassGAN samples + soft logits, or small pretrained LM | **Yes** (exact log-prob) | Best overall replacement for multi-GPU password generation |
| 2 | **Byte-Level Encoder-Decoder (`ByT5`)** | 300M (`small`) – 580M (`base`) | **Excellent** (DDP/FSDP, `bf16`) | No (foundation FT) | **Pretrained Hugging Face weights** (`google/byt5-*`) | **Yes** | Arbitrary Unicode, long passwords, masked/prefix completion |
| 3 | **Small Pretrained LLM + LoRA / QLoRA** (`SmolLM2`, `Qwen2.5-0.5B`, `Llama-3.2-1B`) | 135M–1.5B | **Excellent** (FSDP/DeepSpeed, high FLOPs/byte) | No (foundation FT) | **Pretrained trillion-token weights** | **Yes** | Passphrases, human patterns, dates, multilingual words, leet-speak |
| 4 | **Byte-Level State-Space Model (`Mamba` / `Mamba-2`)** | 20M–370M | **Very Good** (`bf16`, fused scan kernels, `O(L)` seq) | No (distillation / FT) | Pretrained Mamba checkpoints or PassGAN distillation | **Yes** | Long passwords & passphrases (20–128+ chars) |
| 5 | **Discrete Character/Byte Diffusion** (D3PM / MDLM-style) | 25M–300M | **Very Good** (large batches, no critic loop) | No (encoder init / distill) | `ByT5`/`CANINE` encoder init + PassGAN samples | Approx. (likelihood bound) | Non-autoregressive parallel sampling & infilling |
| 6 | **Scaled PassGAN (Wide/Deep 1D ResNet WGAN-GP)** | 25M–150M (`layer_dim=512–1024`) | **Moderate** (still hampered by WGAN-GP loop) | **Yes** (Net2WiderNet / Net2DeeperNet) | **Direct weight widening** from `pretrained` / `commonu11` / `csho10` | No | Minimal-change evolution keeping exact GAN workflow |
| 7 | **Causal Dilated ConvNet (WaveNet-style AR)** | 5M–50M | **Good** (single CE loss, no double-backprop) | Partial (char vocab / soft-logit distillation) | White-box distillation from PassGAN softmax output | **Yes** | Simple CNN-only successor without self-attention |
| 8 | **Multi-Layer LSTM / GRU LM** (cuDNN fused RNN) | 5M–50M | **Moderate–Good** (huge batches; sequential across length) | No (distillation) | PassGAN sample pretraining or target wordlist | **Yes** | Classic fast ordered enumeration (short passwords) |
| 9 | **Hybrid: Autoregressive Transformer + PassGAN Reranker** | 50M–500M + 1M | **Very Good** (train Transformer distributedly; score locally) | Keeps PassGAN alive | Existing checkpoints act as teacher / auxiliary scorer | **Yes** (reranked) | Gradual migration while reusing existing trained checkpoints |

---

## 2.5 Recommended Winner (Staying on TensorFlow — Latest `2.22.1`)

> **Winner: Byte/Character Decoder-Only Transformer (~25M–90M params) on TensorFlow `2.22.1` + Keras 3**
>
> You do **not** need to leave TensorFlow. The #1 architecture runs cleanly on the latest stable **TensorFlow `2.22.1`** (Dec 2026, which patches XLA GPU compiler issues from `2.22.0`; `2.22.0` also added Python 3.14 support and optional `tensorflow-cuda13` packages, and separated `tensorboard` from the default install). Run it in native **TF2 eager/graph mode** (separate file/CLI, **never** calling `tf.compat.v1.disable_v2_behavior()`), leaving [models.py](file:///home/user/projects/PassGAN/models.py) and all legacy checkpoints intact.

| Component | TensorFlow `2.22.1` / Keras 3 Stack | Why It Wins |
| --- | --- | --- |
| **Model** | Pure `keras` / `tf.keras` Causal Transformer (raw bytes `vocab=256` or `charmap.pickle`) | 1 forward/backward cross-entropy step instead of `10 critic + 1 gen` + double-backprop; exact log-probs enable ordered enumeration |
| **Attention** | `keras.layers.MultiHeadAttention` / `GroupedQueryAttention` + `keras.config.enable_flash_attention()` | Uses fused Flash Attention automatically in `bfloat16`/`float16` where backend/hardware supports it |
| **Single-GPU Config** | `8` layers, `d_model=512`, `8` heads (~25M–30M params) | Fits comfortably on 8 GB GPUs (e.g., RTX 4060) with high SM utilization |
| **Multi-GPU Config** | `12` layers, `d_model=768`, `12` heads (~85M–90M params) | Compute-bound enough for real multi-GPU scaling efficiency |
| **Multi-GPU Strategy** | `tf.distribute.MirroredStrategy()` | Built-in NCCL AllReduce across GPUs (replaces manual `/GPU:0` `average_gradients`) |
| **Multi-Node LAN** | `tf.distribute.MultiWorkerMirroredStrategy()` | Native `CollectiveAllReduce` across workers (still best with large global batches / fast LAN) |
| **Mixed Precision** | `keras.mixed_precision.set_global_policy("mixed_bfloat16")` (RTX 30xx/40xx+) or `"mixed_float16"` | Unlocks Tensor Cores and halves activation memory/bandwidth |
| **Kernel Fusion** | `@tf.function(jit_compile=True)` (XLA) | Fuses attention, LayerNorm, and MLP ops and cuts Python dispatch overhead |
| **Input Pipeline** | `tf.data.Dataset` (`.batch(...).prefetch(tf.data.AUTOTUNE)`) | Overlaps CPU/disk I/O with GPU execution and auto-shards across replicas |
| **Transfer from PassGAN** | Black-box distillation from fast GPU-only `sample.py` (or soft-logit KL from `Generator`) | Zero checkpoint conversion risk; fine-tune afterward on your real dictionary |

```bash
# Latest stable TensorFlow + Keras 3 (pin numpy<2.6.0 due to tensorflow#131900;
# tensorboard is now installed separately if wanted)
pip install --upgrade "tensorflow[and-cuda]>=2.22.1,<3.0.0" "keras>=3.12.0,<4.0.0" "numpy>=2.1.0,<2.6.0"
# Optional: KerasHub for pretrained Transformer backbones
pip install --upgrade keras-hub
```

**Status:** Implemented as PassGAN 3.0 in standalone native TF2/Keras 3 modules leaving legacy [models.py](file:///home/user/projects/PassGAN/models.py) untouched: [transformer_model.py](file:///home/user/projects/PassGAN/transformer_model.py), [transformer_train.py](file:///home/user/projects/PassGAN/transformer_train.py), [transformer_sample.py](file:///home/user/projects/PassGAN/transformer_sample.py), and [tests/test_transformer.py](file:///home/user/projects/PassGAN/tests/test_transformer.py). Exact preset sizes: `tiny` (`467,328`), `small` (`25,518,592`), `medium` (`85,503,744`), `large` (`202,138,624`). Full CLI docs and 20 tuned command examples are now in [README.md](file:///home/user/projects/PassGAN/README.md) and [TUNING.md](file:///home/user/projects/PassGAN/TUNING.md).

**TensorFlow pretrained-model caveat:** Newer Hugging Face checkpoints (`SmolLM2`, `Qwen2.5`, `Llama-3.2`) are mostly PyTorch/safetensors-first. If you want off-the-shelf Keras/TF pretrained weights, prefer **`keras-hub`** (or legacy TF `ByT5` checkpoints where compatible). For maximum reliability on **TensorFlow `2.22.1`**, a pure Keras 3 / `tf.keras` Byte-Transformer warm-started via PassGAN distillation is the lowest-risk path.

---

## 3. Detailed Breakdown of Top Candidates

### 1. Byte/Character Decoder-Only Transformer (Top Recommendation)
A causal Transformer operating directly on raw bytes (`vocab = 256`) or a cleaned ASCII/UTF-8 character map (reusing `charmap.pickle`) with **next-character cross-entropy loss**.

- **Pros:**
  - Single forward + backward loss per step (no `critic_iters = 10`, no `3× Discriminator`, no double backpropagation).
  - Exact log-probabilities enable **ordered enumeration** (highest-probability guesses first) and prefix/policy conditioning.
  - Stable training with smooth loss curves; no GAN mode collapse or delicate WGAN-GP tuning.
  - Clean KV-cache autoregressive sampling and mature ecosystem (`DDP`, `FSDP`, `torch.compile`, FlashAttention).
- **Cons:**
  - No direct weight transfer from PassGAN's Conv1D checkpoints (requires distillation from `sample.py` or soft logits).
  - Must run in native TF2 (`tf.keras` + `@tf.function(jit_compile=True)` + `MirroredStrategy`) — cannot use `tf.compat.v1.disable_v2_behavior()` (or use PyTorch 2.x/JAX if you ever switch backends).
  - Self-attention is `O(L²)` in sequence length (negligible for `L <= 32`, noticeable for long `L >= 128` passphrases).
  - Small configs (`< 10M` params) can still be latency-bound on multi-GPU PCIe without gradient accumulation.
- **Performance Profile:**
  - *Training throughput:* **High** — dense `GEMM` + FlashAttention saturate Tensor Cores in `bf16`/`fp16`.
  - *Multi-GPU scaling:* **Excellent** at 50M–350M params (near-linear on NVLink; strong on PCIe with gradient accumulation).
  - *LAN scaling (1 Gbps):* **Poor** for per-step sync, **Good** with Local-SGD/DiLoCo-style sync every 50–500 steps.
  - *Sampling throughput:* **High** at large batches with KV-caching (slightly slower than one-shot PassGAN per forward pass, but far higher *hits per guess* due to ordered probability output).
  - *VRAM footprint:* Low–moderate (~0.5–4 GB for 10M–100M in `bf16` + AdamW; larger with big KV batches).

---

### 2. Pretrained Byte-Level `ByT5` (`google/byt5-small`, `google/byt5-base`)
An encoder-decoder Transformer already pretrained on raw UTF-8 bytes from massive multilingual text corpora.

- **Pros:**
  - **True transfer learning out of the box** — pretrained on raw UTF-8 bytes (zero `<unk>` tokens).
  - Handles arbitrary symbols, spaces, Unicode, and long passwords/passphrases natively.
  - Already encodes real language morphology, dates, keyboard words, and multilingual vocabulary.
  - Supports masked infilling, prefix→suffix completion, and policy-conditioned generation.
- **Cons:**
  - Encoder-decoder architecture adds extra overhead and slower generation than a compact decoder-only model.
  - 300M–580M params needs more VRAM and compute for both training and sampling.
  - Overkill for strictly short (`<= 10` char), ASCII-only, high-volume raw candidate dumps.
  - Pretraining objective (span corruption) slightly mismatches pure next-character password sampling until fine-tuned.
- **Performance Profile:**
  - *Training throughput:* **Moderate–High** (compute-bound, strong Tensor Core utilization in `bf16`).
  - *Multi-GPU scaling:* **Excellent** on 2×–8× GPUs with `DDP`/`FSDP` + `bf16`.
  - *LAN scaling (1 Gbps):* **Poor–Moderate** for synchronous `DDP` (large gradient payload); use gradient accumulation or Local-SGD.
  - *Sampling throughput:* **Low–Moderate** (heavier encoder+decoder pass per sequence than 10M–50M char GPT or PassGAN).
  - *VRAM footprint:* Moderate (~4–10 GB for `byt5-small` full FT in `bf16`; lower with LoRA).

---

### 3. Small Pretrained Causal LLMs + LoRA / QLoRA (`SmolLM2-135M/360M`, `Qwen2.5-0.5B`, `Llama-3.2-1B`)
Modern open-weight foundation models trained on trillions of web/code tokens.

- **Pros:**
  - **Strongest real-world human-knowledge transfer** (pop culture, names, dates, leet-speak, phrases, multilingual words).
  - Plug-and-play tooling (`transformers`, `PEFT`/LoRA, `FSDP`, `DeepSpeed ZeRO`, `vLLM` for fast batched sampling).
  - LoRA/QLoRA dramatically reduces trainable memory and gradient traffic across GPUs/nodes.
  - High parameter count makes multi-GPU scaling much more efficient than tiny models.
- **Cons:**
  - BPE subword tokenizers split random character/digit suffixes awkwardly compared to raw byte/char models.
  - Much heavier per-password sampling cost than PassGAN or a 25M byte Transformer.
  - Risk of memorizing generic web text or refusing/biasing patterns without clean domain fine-tuning.
  - Larger disk checkpoints (0.3–3 GB) and higher VRAM baseline.
- **Performance Profile:**
  - *Training throughput:* **Moderate–High** per FLOP (highly compute-bound; LoRA trims backward + optimizer cost).
  - *Multi-GPU scaling:* **Excellent** (best FLOPs-to-communication ratio; LoRA syncs only megabytes of adapter gradients!).
  - *LAN scaling (1 Gbps):* **Moderate–Good with LoRA** (tiny adapter sync payload) + gradient accumulation; poor for full-parameter sync every step.
  - *Sampling throughput:* **Low–Moderate** raw `pw/s`, but strong **recall/hits per guess** on passphrases and human words.
  - *VRAM footprint:* Moderate–High (~2–8 GB with QLoRA/LoRA in `bf16`; ~8–24 GB for full FT at 0.5B–1B).

---

### 4. Byte-Level State-Space Model (`Mamba` / `Mamba-2`)
Selective SSMs scale linearly (`O(L)`) with sequence length rather than quadratically (`O(L²)`).

- **Pros:**
  - Linear `O(L)` time and constant inference state — shines on **long passwords and passphrases** (`20–128+` chars).
  - No KV-cache growth during generation (high batch sizes during sampling).
  - Single cross-entropy loss with exact autoregressive log-probabilities.
  - `Mamba-2` leverages Tensor Core matmuls cleanly.
- **Cons:**
  - Ecosystem is less mature than Transformers (`mamba-ssm` / `causal-conv1d` CUDA build headaches, Linux-first).
  - Fewer pretrained byte-level checkpoints available than `ByT5` or causal LLMs.
  - On short passwords (`seq_length = 8–12`), the `O(L)` advantage over FlashAttention disappears.
  - No direct weight transfer from PassGAN checkpoints.
- **Performance Profile:**
  - *Training throughput:* **High** on long sequences (`L >= 64`); comparable to Transformers on short sequences.
  - *Multi-GPU scaling:* **Very Good** with `bf16` + `DDP`/`FSDP`.
  - *LAN scaling (1 Gbps):* **Poor** for per-step sync; **Moderate** with gradient accumulation / Local-SGD.
  - *Sampling throughput:* **High** on long passphrases (no growing KV-cache bottleneck).
  - *VRAM footprint:* Low–Moderate (scales linearly with sequence length).

---

### 5. Discrete Character/Byte Diffusion (D3PM / MDLM-Style)
Iteratively denoises masked/corrupted character sequences in parallel across the entire password length.

- **Pros:**
  - Full bidirectional context makes it uniquely strong for **password infilling and mask recovery** (e.g., `P@ss????2026`).
  - Simple cross-entropy denoising objective — stable training, no GAN critic or double-backprop.
  - Generates all character positions in parallel per denoising step.
  - Can initialize transformer blocks from pretrained byte encoders (`CANINE` / `ByT5` encoder).
- **Cons:**
  - Sampling requires `T` iterative passes (typically `8–32`), which slows raw `pw/s` compared to one-shot PassGAN.
  - Does **not** yield exact greedy left-to-right probabilities for optimal ordered enumeration (only approximate ELBO bounds).
  - More sensitive to noise-schedule design and step-count tuning.
  - Fewer turnkey libraries and pretrained password-adjacent checkpoints.
- **Performance Profile:**
  - *Training throughput:* **High** (fully parallel masked prediction, ideal for Tensor Cores and `bf16`).
  - *Multi-GPU scaling:* **Very Good** (large batches, no critic loop, clean `DDP`/`FSDP`).
  - *LAN scaling (1 Gbps):* **Poor** for per-step sync; **Moderate** with large gradient accumulation.
  - *Sampling throughput:* **Low–Moderate** (bounded by `T` iterative denoising steps).
  - *VRAM footprint:* Low–Moderate (similar to an encoder-only Transformer of the same size).

---

### 6. Scaled PassGAN (Wide/Deep 1D ResNet WGAN-GP) — *Only Direct Weight-Transfer Path*
Keeping the exact PassGAN architecture family ([models.py](file:///home/user/projects/PassGAN/models.py)) while scaling `layer_dim` (`128 → 512` or `1024`) and `NUM_RES_BLOCKS` (`5 → 10–16`).

- **Pros:**
  - **Only candidate with true direct weight transfer** (`Net2WiderNet` / `Net2DeeperNet`) from existing `pretrained`, `commonu11`, and `csho10` checkpoints.
  - Preserves exact PassGAN pipeline, `charmap.pickle`, and one-shot parallel sampling (no autoregressive decoding loop).
  - Larger layers increase FLOPs per step enough to partially hide NVLink/PCIe latency on big GPUs.
- **Cons:**
  - **Inherits WGAN-GP's fundamental tax:** `critic_iters = 10`, `3× Discriminator`, and double backpropagation on every critic step.
  - Still prone to GAN instability, mode collapse, and hard-to-diagnose convergence.
  - **No exact probabilities** (blind sampling only — no ordered highest-probability-first enumeration).
  - Worse recall and distributed scaling **per GPU-hour** than autoregressive Transformers.
- **Performance Profile:**
  - *Training throughput:* **Low–Moderate** per effective generator update (11× work per iteration + double-backprop).
  - *Multi-GPU scaling:* **Moderate** (only starts paying off at `layer_dim >= 512` with large batches and NVLink; still poor over PCIe at small sizes).
  - *LAN scaling (1 Gbps):* **Poor** (frequent critic updates × huge weight/gradient sync volume).
  - *Sampling throughput:* **Very High** (single forward pass per batch generates all characters simultaneously).
  - *VRAM footprint:* Moderate–High during training (double-backprop stores extra activation graphs for `disc_interpolates`).

---

### 7. Causal Dilated ConvNet (WaveNet-Style AR)
Keeps PassGAN's 1D convolution DNA while switching from WGAN-GP to **single-step autoregressive cross-entropy**.

- **Pros:**
  - Eliminates `critic_iters = 10`, `3× Discriminator`, and double backpropagation — **massive training speedup per step** over PassGAN.
  - Exact log-probabilities enable ordered enumeration.
  - Clean **white-box soft-logit distillation** target from PassGAN's `Generator` softmax output.
  - Very simple architecture with low memory overhead and easy TF2/PyTorch implementation.
- **Cons:**
  - Fixed receptive field limits long-range dependency modeling on passphrases compared to Transformers/Mamba.
  - Usually lower peak quality/recall than a well-tuned byte-level Transformer of similar compute.
  - Small parameter counts can still be latency-bound across multi-GPU PCIe without large batches.
  - No direct weight transfer from PassGAN's non-causal ResBlocks.
- **Performance Profile:**
  - *Training throughput:* **High** (100% parallel teacher-forced Conv1D across sequence length).
  - *Multi-GPU scaling:* **Good** at larger channel widths (`256–512+`) and large batches; mediocre when kept tiny.
  - *LAN scaling (1 Gbps):* **Poor** for per-step sync; **Moderate** with gradient accumulation.
  - *Sampling throughput:* **Moderate** (autoregressive step-by-step decoding unless using incremental ring buffers).
  - *VRAM footprint:* **Very Low** (no quadratic attention matrix, no double-backprop graph).

---

### 8. Multi-Layer LSTM / GRU Language Model (cuDNN Fused RNN)
Classic recurrent character language model optimized with fused cuDNN kernels.

- **Pros:**
  - Mature, simple, and well-studied for password guessing (historically strong baseline on short passwords).
  - Exact probabilities support fast priority-queue ordered enumeration.
  - Tiny VRAM footprint lets you run massive batch sizes on modest GPUs.
  - Stable cross-entropy training with zero GAN instability.
- **Cons:**
  - **Sequential recurrence across `seq_length`** prevents full parallelization along the sequence during training (hurts on long passphrases).
  - Inferior long-range modeling and multi-GPU scaling compared to Transformers and `Mamba-2`.
  - No direct weight transfer from PassGAN checkpoints.
  - Less flexible for masked infilling or rich policy conditioning than `ByT5`/diffusion.
- **Performance Profile:**
  - *Training throughput:* **Moderate–High** on short sequences (`<= 12` chars) with huge batches; **Low** on long sequences.
  - *Multi-GPU scaling:* **Moderate** (good only with very large batches and deep/wide hidden states, e.g. `1024–2048`).
  - *LAN scaling (1 Gbps):* **Poor** for per-step sync.
  - *Sampling throughput:* **High** on short passwords (tiny constant hidden state, fast step kernel).
  - *VRAM footprint:* **Very Low** (among the lightest candidates).

---

### 9. Hybrid: Autoregressive Transformer + PassGAN Reranker
Trains a distributed byte/char Transformer (or LoRA LLM) as the primary generator while keeping existing PassGAN checkpoints as a fast auxiliary teacher or discriminator-based scorer/reranker.

- **Pros:**
  - **Zero wasted work** — reuses existing trained PassGAN checkpoints immediately during migration.
  - Combines the Transformer's distributed training efficiency and exact enumeration with adversarial realism filtering.
  - Easy to A/B test against pure PassGAN on the exact same held-out evaluation split.
- **Cons:**
  - Highest system complexity (two models, two runtimes/frameworks, two checkpoint lifecycles).
  - Extra scoring/reranking latency during candidate generation pipelines.
  - Adds little value if a well-trained Transformer already dominates PassGAN on all metrics.
- **Performance Profile:**
  - *Training throughput:* **High** (only the Transformer trains distributedly; PassGAN stays frozen).
  - *Multi-GPU scaling:* **Very Good** (inherits the Transformer's `DDP`/`FSDP` scaling).
  - *LAN scaling (1 Gbps):* **Same as the primary Transformer**; PassGAN reranking runs completely embarrassingly parallel per worker.
  - *Sampling throughput:* **Moderate** (Transformer generation speed minus fast PassGAN scoring overhead).
  - *VRAM footprint:* Moderate (Transformer VRAM + tiny ~10–100 MB footprint for frozen PassGAN).

---

### Side-by-Side Relative Performance Summary (Qualitative)

*Qualitative architectural profiles (not measured benchmarks — always validate on your target GPU and dictionary):*

| Model | Training Speed (1 GPU) | Multi-GPU Scaling (PCIe / NVLink) | LAN Scaling (1 Gbps) | Sampling Speed (`pw/s`) | Quality / Hits per Guess | VRAM Needed |
| --- | --- | --- | --- | --- | --- | --- |
| **Current PassGAN (`models.py`)** | Low–Moderate (11×/iter) | Poor / Poor | Very Poor | **Very High** (one-shot) | Moderate | Low |
| **1. Byte/Char Decoder Transformer** | **High** | **Good / Excellent** | Poor (Good w/ DiLoCo) | High (KV-cache) | **Very High** (exact order) | Low–Moderate |
| **2. `ByT5` (`small`/`base`)** | Moderate–High | **Good / Excellent** | Poor–Mod | Low–Moderate | **Very High** (Unicode/long) | Moderate |
| **3. Small LLM + LoRA (`0.1–1B`)** | Moderate–High | **Very Good / Excellent** | **Mod–Good (LoRA)** | Low–Moderate | **Very High** (passphrases) | Moderate–High |
| **4. `Mamba` / `Mamba-2`** | **High** (long seq) | **Good / Very Good** | Poor–Mod | **High** (long seq) | High | Low–Moderate |
| **5. Discrete Byte Diffusion** | High | **Good / Very Good** | Poor–Mod | Low–Moderate (`T` steps) | High (best infilling) | Low–Moderate |
| **6. Scaled PassGAN (Wide/Deep)** | Low–Moderate | Poor / Moderate | Very Poor | **Very High** (one-shot) | Moderate–High | Moderate–High |
| **7. Causal WaveNet ConvNet** | **High** | Moderate–Good / Good | Poor–Mod | Moderate | High | **Very Low** |
| **8. cuDNN LSTM / GRU** | Moderate–High (short) | Poor–Mod / Moderate | Very Poor | High (short) | High (short) | **Very Low** |
| **9. Hybrid (Transformer + PassGAN)** | High (Transformer) | Good / Very Good | Same as primary | Moderate (rerank tax) | **Very High** | Moderate |

---

## 4. Four Transfer Learning Paths from Existing PassGAN Checkpoints

| Strategy | Compatible Targets | How It Works | Preserves Existing Checkpoints? |
| --- | --- | --- | --- |
| **A. Direct Weight Transfer** (`Net2WiderNet` / `Net2DeeperNet`) | Scaled PassGAN only | Load `pretrained` / `commonu11` / `csho10` weights into widened/deepened Conv1D ResBlocks (same `charmap.pickle`). | **Yes** (exact initial equivalence) |
| **B. Black-Box Sample Distillation** | **Any** model (Transformer, Mamba, Diffusion, RNN) | Generate 50M–200M synthetic candidates via fast GPU-only `sample.py`, pretrain the student model on them, then fine-tune on real target wordlists. | Yes (PassGAN acts as teacher) |
| **C. White-Box Soft-Logit Distillation** | Character/byte Transformer, WaveNet, Mamba, RNN | Capture `Generator`'s softmax output tensor (`[batch, seq_len, vocab]` at [models.py](file:///home/user/projects/PassGAN/models.py#L71-L72)) as soft KL-divergence teacher distributions alongside real data. | Yes (richer dark knowledge than hard strings) |
| **D. External Foundation Model Transfer** | `ByT5`, `SmolLM2`, `Qwen2.5-0.5B`, `Llama-3.2-1B`, `Mamba` | Start from public pretrained weights and fine-tune (full FT or LoRA) on cleaned password datasets (`data/clean.py`). | Keeps PassGAN separate as optional ensemble/reranker |

---

## 5. Distributed Training Reality Check by Interconnect

Even with a much larger replacement model, **interconnect speed dictates which parallelism works**:

| Hardware / Interconnect | Recommended Architecture & TensorFlow 2.x Strategy |
| --- | --- |
| **Single GPU (e.g., RTX 4060 8 GB)** | Current PassGAN (`--device gpu --xla`) **or** 25M–30M `tf.keras` Byte-Transformer (`mixed_bfloat16` + `@tf.function(jit_compile=True)`). |
| **2×–4× GPUs over PCIe (no NVLink)** | 50M–150M `tf.keras` Byte-Transformer with **`MirroredStrategy` + `mixed_bfloat16` + gradient accumulation** (`4–16` micro-batches to hide PCIe latency). |
| **4×–8× GPUs with NVLink** | 150M–500M+ `tf.keras` Byte-Transformer or `keras-hub` / `ByT5` with **`MirroredStrategy` + `mixed_bfloat16` + XLA**. |
| **Multiple Computers over 1 Gbps LAN** | Standard per-step synchronous `MultiWorkerMirroredStrategy` stays bottlenecked by Ethernet latency. Use **Local-SGD / DiLoCo-style** averaging (sync every `H = 50–500` steps) or **keep LAN nodes for embarrassingly parallel sampling (`sample.py`)**. |

---

## 6. Suggested Migration Roadmap (Without Breaking PassGAN)

Keep [models.py](file:///home/user/projects/PassGAN/models.py) and existing `tf.compat.v1` scripts intact while evaluating the TensorFlow 2.x replacement side by side:

1. **Keep current PassGAN as the baseline** — generate a held-out benchmark split and record `ms/iter`, `pw/s`, JSD (`js1`–`js4`), and **hit rate / guess-number curve** (`hits @ 10⁶, 10⁷, 10⁸`).
2. **Export a distillation corpus** using GPU-only [sample.py](file:///home/user/projects/PassGAN/sample.py) (optionally capturing soft probabilities for white-box distillation).
3. **Prototype a 25M–90M `tf.keras` Byte-Level Causal Transformer** in a standalone TF2 module (e.g., `transformer_tf.py`, using `MirroredStrategy`, `mixed_bfloat16`, `tf.data`, and `@tf.function(jit_compile=True)`) to measure **true multi-GPU scaling efficiency** (`2 GPU speedup / 1 GPU throughput`).
4. **Optionally test `keras-hub` / TF `ByT5` transfer learning** specifically on longer passwords and passphrases (`seq_length >= 12`).
5. **Only adopt a replacement** if it beats single-GPU PassGAN on **both** distributed scaling efficiency **and** held-out password crack/guess-number recall per GPU-hour.

---

## 7. Responsible Use Note

Any replacement or transfer-learned password model must be used strictly for **authorized security auditing**, defensive password-strength evaluation, and academic research, with explicit permission from system owners (matching the ethical use policy in [README.md](file:///home/user/projects/PassGAN/README.md)).
