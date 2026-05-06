# VEIL — Full Experiment Log

Project context document up to 2026-05-05.
Captures everything we tried, the results, the bugs, and the diagnoses.

---

## 0. Executive summary

**End state**: VEIL in its original form (BPE + dual head with CE) **does not work** at 10M params, 2500 steps. After multiple attempts to mitigate mode collapse, we identified the problem as **fundamentally about optimization**, not architecture.

**What we did achieve**:
- ✅ Full end-to-end pipeline works (rendering, training, eval, OCR)
- ✅ MI300X / ROCm hardware running on fp32
- ✅ **Char-level supervised pre-trained pixel head produces legible text** (loss 0.026, visually perfect samples)
- ✅ Char-level VEIL with alignment loss successfully renders the first BLANK position

**What does NOT work**:
- ❌ Pure pixel MSE → mode collapse to "average glyph"
- ❌ Image-GPT-style pixel CE → mode collapse to "white background"
- ❌ Dual-head MSE+CE → CE dominates, equivalent to parallel decoding
- ❌ Class weighting (text_weight=20-50) → partial mode collapse, not fully broken
- ❌ Inverted rendering → persistent mode collapse with early plateau
- ❌ Char-level VEIL with alignment → only BLANK_0 works, distant positions collapse

**Final diagnosis**: parallel decoding is inherently hard; image-as-medium does not solve the difficulty of predicting N distant tokens in parallel — it only makes the problem visible.

---

## 1. Hardware and environment

**AMD Cloud droplet (DigitalOcean GPU Droplets)**
- GPU: AMD Instinct MI300X VF (192 GB HBM3, gfx942)
- Image: `2.6.0---ROCm-7.0-gpu-mi300x1-192gb-devcloud-atl1`
- OS: Ubuntu, Python 3.12.3
- PyTorch: 2.5.1+rocm6.2 (installed via `--index-url https://download.pytorch.org/whl/rocm6.2`)
- Cost: ~$2-3/h per instance

**Layout on droplet**: `/root/veil_code/` with the full repo. Checkpoints in `/root/veil_code/checkpoints/`. Logs in `/root/veil_code/*.log`.

**Local layout on Mac**: synced source code, downloaded samples and results.

---

## 2. Initial architecture (from spec)

Key components (see `veil_model_spec.md`):
- **Causal transformer with N BLANK positions** appended to the context
- **Pixel head**: each BLANK hidden state → transposed convs → slice (H, W) → horizontal concat → image (H, W*N)
- **Vocab head** (training-time only): hidden states → 50,257 logits → auxiliary CE
- **CNN refiner** with FiLM conditioning from BLANK hidden states
- **External OCR** (PaddleOCR/Tesseract) at inference

**Original loss**: `α·MSE_pixels + β·CE_tokens + MSE_refined_CNN`

---

## 3. Original experimental plan (3 phases)

- **Phase 1 — 1M params, Colab T4**: gate. 8 configs.
- **Phase 2 — 10M params, MI300X**: real BPB and wall-clock. (← where we ran)
- **Phase 3 — 50M-100M params**: scaling confirmation.

Due to Colab limits (~2h), we jumped directly to Phase 2.

---

## 4. Bugs found and fixes

### 4.1 PyTorch ROCm wheel
PyTorch is NOT preinstalled in the MI300X image.
Fix: `pip install --break-system-packages torch --index-url https://download.pytorch.org/whl/rocm6.2`

### 4.2 PaddleOCR doesn't work on ROCm
Paddle has no stable wheels for ROCm 7.0.
Fix: use Tesseract (`apt install tesseract-ocr` + `pip install pytesseract`).

### 4.3 bf16 + CNN crash on ROCm
`Memory access fault by GPU node-1` with bf16 + CNN refiner.
Fix: `mixed_precision: false` in all 10M configs.

### 4.4 Canvas not divisible by N
`assert slice_w * n_blanks == canvas_w` fails for N=5 (128/5=25.6).
Fix: force the canvas to a multiple of `n*8`:
```python
def canvas_width_for_n(n):
    if n == 1: cpt = 4.0
    elif n <= 4: cpt = 2.0
    else: cpt = 1.5
    target = n * cpt * CHAR_W
    g = n * 8
    return max(g, math.ceil(target / g) * g)
```
N=1→64, N=4→96, N=5→120, N=20→480.

### 4.5 nohup buffering hides progress
`phase2.log` only shows initial warnings.
Fix: `python -u` (unbuffered) for all launches.

### 4.6 FiLM with expand+permute+reshape on 5D tensor
GPU memory access fault on ROCm.
Fix: use `repeat_interleave` instead of expand+reshape:
```python
gamma = gamma.transpose(1, 2).contiguous()
gamma = gamma.repeat_interleave(slot_w, dim=2)
gamma = gamma.unsqueeze(2)
```

### 4.7 `@torch.no_grad()` blocking probe training
`RuntimeError: element 0 of tensors does not require grad`.
Fix: remove the decorator, use `with torch.no_grad():` only during eval.

### 4.8 Tesseract config with quotes breaks shlex
`ValueError: No closing quotation`.
Fix: use a simple `--psm 7` config without a whitelist.

### 4.9 Scale mismatch between pretrain and VEIL transformer
The pretrained pixel head was trained with embed std=0.02 (norm ~0.32).
The transformer outputs are LayerNormed (std=1, norm ~16).
The pixel head sees inputs 50x bigger than expected.
Fix: add a LayerNorm in pretrain BEFORE the pixel head, and the same LN in char-level VEIL.

---

## 5. Experiments run (chronological)

### 5.1 Initial Phase 2 — 8 configs with CE+pixel dual head

**Configs**: gpt_10m, parallel_n4/n5/n20, veil_n5_nocnn/n5/n20_nocnn/n20
**Hyperparams**: batch=128, steps=2500, lr=6e-4, fp32, alpha=1.0, beta=1.0
**Times**: gpt 11min, parallels ~4-7 min, VEIL ~10-12 min. Total ~1.5h.

**Final loss results**:
| Config | Loss type | Final loss |
|--------|-----------|------------|
| gpt_10m | CE nats | 5.02 |
| parallel_n4 | CE | 7.48 |
| parallel_n5 | CE | 7.72 |
| parallel_n20 | CE | 7.40 |
| veil_n20_nocnn (CE+MSE) | mixed sum | 7.78 |

**Diagnosis**: VEIL with dual head behaved identically to parallel decoding. CE scale is ~7, MSE scale ~0.05 → CE dominates the gradient, MSE is invisible.

### 5.2 Pivot to pixel-only — drop the vocab head

**Change**: `use_vocab_head: false` in the 4 VEIL configs.

**Results**:
| Config | Final loss | Component |
|--------|-----------|-----------|
| veil_n5_nocnn | 0.074 | pixel_draft |
| veil_n5 (CNN) | 0.148 | pixel_draft + pixel_refined |
| veil_n20_nocnn | 0.081 | pixel_draft |
| veil_n20 (CNN) | 0.162 | sum |

**Observation**: pixel_refined ≈ pixel_draft → CNN doesn't contribute.

### 5.3 N=1 experiment — image-as-medium, isolated

**Hypothesis**: if VEIL N=1 beats GPT (both predict 1 token/step), the image contributes without parallel decoding.

**Results**:
- veil_n1_nocnn: loss 0.067
- veil_n1: loss 0.134

### 5.4 BPB eval — probe + OCR

**Probe-BPB**: linear probe over BLANK hiddens. DID NOT converge (loss bouncing 7-9).

**Results**:
| Config | BPB |
|--------|-----|
| gpt_10m (direct CE) | **1.64** |
| parallel_n4/5/20 (direct) | 2.49/2.47/2.48 |
| veil_n1_nocnn (probe) | 2.71 |
| veil_n1 (probe) | 2.66 |
| veil_n5_nocnn/n5 (probe) | 2.70 |
| veil_n20_nocnn/n20 (probe) | 2.56 |

**OCR-BPB** (Tesseract):
- veil_n1_nocnn/n1: BPB 3.68, accuracy **0%** (max BPB when OCR decodes nothing)

**Verdict**: VEIL loses to parallel at every N. Smallest gap at N=20 (0.08).

### 5.5 Visual inspection — mode collapse confirmed

`scripts/dump_samples.py` generates 4 samples per config (GT, draft, refined).

**Critical finding**: ALL pixel-only VEIL configs produce the character "ã" repeated N times, identical at every slot. Mode collapse to "average glyph".

**Cause**: pixel MSE has a trivial minimum = predict the average. Without a gradient pushing for diversity, the model stays there.

### 5.6 Image-GPT pivot — pixel-level CE

**Implementation**: VEILImageGPTModel with a pixel head outputting 256 logits/pixel. Pixel-level CE loss.

**Result**: loss 5.54 → 0.65 nats. **But mode collapse to "white background"** — the model learns "predict 255 with high confidence" because 80-90% of pixels are white.

### 5.7 Aggressive class weighting (text_weight=20)

**Hypothesis**: weighting non-white pixels 20x forces the model to optimize text, not background.

**Result at 200 steps**: vertical bands with contrast, escaped the "average gray glyph". Loss bouncing 8.4-9.1.

**Result at 2500 steps (text_weight=50)**: loss stuck at 8.7-8.9 from step 1000. Repeated band patterns per slot, no letter shapes.

**Diagnosis**: weighting moves the model out of the trivial minimum but it finds another local one (generic dark bands).

### 5.8 Inverted rendering (white text on black background)

**Hypothesis**: invert the majority class (now 80% are text pixels, not background). Eliminates the trivial incentive of "predict background".

**Result at 200 steps**: 5 distinct slots with bright boxes. More spatial structure. Loss 7.86.

**Result at 2500 steps**: loss plateaus at 7.85 from step 200. 2300 extra steps add nothing. The boxes remain identical between slots.

**Diagnosis**: inversion fixed the imbalance but did not break the second mode collapse (predict the average pattern within each slot).

### 5.9 Char-level pre-training of the pixel head ✅ SUCCESS

**Insight**: with BPE (50,257 vocab), the model has to learn 50K glyph templates. With char-level (128 ASCII), only ~128. Roughly 400x simpler task.

**Implementation** (`scripts/pretrain_pixel_char.py`):
```python
class CharRendererModel:
    embed = Embedding(128, 256)  # char_id → embedding
    ln = LayerNorm(256)            # match VEIL transformer scale
    pixel_head = CharPixelHead()   # decodes → image
def forward(ids):
    return pixel_head(ln(embed(ids)))
```

Loss: weighted MSE (text_weight=20).

**Result**: loss 5.54 → **0.026** in 2500 steps (~1 minute on MI300X).

**Visual** (`samples/char_pretrain_n5_step00002500.png`):
```
"hello" GT  →  "hello" prediction ✅
"world" GT  →  "world" ✅
"abcde" GT  →  "abcde" ✅
"The c" GT  →  "The c" ✅
```

**Perfectly legible text**. Demonstrates that:
1. The pixel head architecture WORKS under the right conditions
2. Mode collapse in VEIL was not about capacity but about optimization
3. Char-level is the scale at which supervised rendering converges in minutes

### 5.10 Char-level VEIL with pre-trained pixel head

**Setup**: VEILCharModel with transformer (vocab=128) + pretrained pixel head (frozen) + tied vocab head.

#### v1: warm-start, fine-tune everything
**Result**: the pixel head got "untrained" during VEIL training. Mode collapse to a blob per slot. Pixel MSE 0.39 (the decoder adapted to the transformer's random outputs).

#### v2: freeze pixel_head + freeze tok_embed
**Hypothesis**: force the transformer to produce hidden states that the pretrained pixel head can decode.
**Result**: pixel MSE 0.53, CE 3.02, still collapsed. The transformer finds the "average of the embedding space" instead of specific embeddings.

#### v3: add alignment loss `MSE(blank_hidden, embed[target])`
**Hypothesis**: force the BLANK hidden to directly match the target char's embedding.
**Result**: align_loss = 0.024 (looked low). But **persistent mode collapse** because of a scale mismatch (embed std=0.02, blank_hidden std~1 from LayerNorm). MSE in absolute scale was misleading.

#### v4: re-pretrain with LayerNorm + correct alignment
**Change**: pretrain now uses `pixel_head(LN(embed(id)))`. Char-level VEIL uses the same LN. Alignment loss compares `LN(blank_hidden)` vs `LN(embed[target])`.

**Result** (final, step 2500):
- pixel MSE 0.97
- char CE 3.58 nats (vs random 4.85)
- align loss 0.85

**Visual**:
- BLANK_0 (slot 1): shows a semi-recognizable "I" or "0" character ✅
- BLANK_1-4: collapsed blobs ❌

**Diagnosis**: alignment partially works. Only the first BLANK position (closest to context) learns. The distant positions (BLANK_2, BLANK_3, BLANK_4) collapse to the trivial minimum. **This is the parallel-decoding problem manifesting visually**: predicting tokens far from context without verification is intrinsically harder.

### 5.11 Perceptual loss with VGG16

**Hypothesis**: pixel MSE collapses because it optimizes pixel-by-pixel. VGG features (pretrained on ImageNet) capture high-level visual structure.

**Setup**:
- VGG16 pretrained, layers 3, 8, 15 (low-level features)
- Loss = LAMBDA_PERC * perceptual + LAMBDA_PIX * pix + LAMBDA_CE * ce + LAMBDA_ALIGN * align
- Char-level N=5, pretrained pixel head + LN frozen, alignment

**Result**: same pattern as without perceptual. BLANK_0 produces a visible char ("G"), BLANK_1-4 collapse. Perceptual loss stuck at 30+. **Perceptual loss did NOT fix mode collapse**.

### 5.12 Differentiable OCR loss

**Idea**: pre-train a small char-classifier CNN (CharOCR), freeze it, use it as a differentiable loss during VEIL training. CE between `ocr(generated_image)` and target_chars.

**Pre-train OCR**: 99.7% accuracy on clean chars (1500 steps, 36 sps). Works perfectly standalone.

**VEIL N=5 with OCR loss**: acc 5%, predictions like "rrrrr", "qqrrr". The images are blobs/bands the OCR confidently classifies as random chars. **OCR loss did not break mode collapse either**.

### 5.13 DECISIVE TEST — char-level VEIL N=1 with OCR loss

**Hypothesis**: if the problem is parallel decoding (predicting distant chars), N=1 (only BLANK_0, no parallelism) should produce legible chars.

**Setup**: pretrained N=1 pixel head, pretrained N=1 OCR (100% acc on clean), all frozen. Trainable: only the transformer.

**Result**: **acc 12.5%, output = uniform gray blob**. Does NOT produce legible chars, refuting the hypothesis.

**Analysis of OCR predictions**:
- GT='D' / OCR_pred='C' (visually similar)
- GT='v' / OCR_pred='n' (similar)
- GT='n' / OCR_pred='o' (similar)
- GT='e' / OCR_pred='q' (similar)

The model learns to produce "something vaguely letter-shaped", but not the specific letter. The OCR classifies the blob as the visually-closest character.

### 5.14 Adapter MLP (final test)

**Hypothesis**: add a trainable MLP between `blank_hidden` and `pixel_head` to translate from "transformer space" to "pretrained embedding space".

**Setup**: VEILCharAdapter (N=1), tok_embed unfrozen, render_adapter (Linear→GELU→Linear) trainable, pixel_head + pixel_input_ln frozen, OCR loss + pixel MSE.

**Result**: acc 7.8%, output = gray blob. **Adapter made it worse** (vs 12.5% without adapter). Extra flexibility didn't help.

### 5.15 Diffusion VEIL (the approach that DOES break mode collapse)

After all the failures with pixel-based losses, we tried **spatial diffusion** on the rendered image. The intuition: noise prediction has a balanced gradient signal by construction (no "average" as a trivial minimum).

**Setup**:
- Transformer + UNet with FiLM conditioning from BLANK hidden states
- Cosine beta schedule, T=1000 timesteps in training
- DDIM sampling with K=4-5 steps at inference
- Loss: noise prediction MSE (standard DDPM)

**5.15.1 Diffusion VEIL N=10 K=4 (2500 steps)**:
- noise loss: 0.0034
- **NO mode collapse** ✅ — outputs are clear letters, distinct per slot
- But random content, NOT matching target ❌
- OCR-BPB: 6.66, accuracy 4.88%
- Diagnosis: the transformer's conditioning isn't reaching the UNet

**5.15.2 Diffusion VEIL N=10 K=4 + auxiliary CE (7500 steps)**:
- Added a `vocab_head` over BLANK hiddens and an auxiliary CE loss
- noise loss: 0.0027
- **Internal CE acc: 18.8%** (vs 5% without auxiliary CE) — conditioning improved
- But OCR-BPB still 6.63 (Tesseract can't read the noisy outputs well)

**5.15.3 Diffusion VEIL N=10 K=4 long (25000 steps)**:
- noise loss: 0.0011 (2.5x better)
- CE acc: 18.9% (no significant change)
- **More training improves image quality but NOT accuracy** ← key
- Confirms: the limit is the info-theoretic limit of parallel decoding, not optimization

**5.15.4 Diffusion VEIL N=1 K=5 (25000 steps) — final sanity test**:
- noise loss: 0.0012
- **CE acc: 51.6%** ← dramatically better
- Without parallelism, the model DOES learn to predict the individual char
- But still below the expected char-GPT baseline (~65%)

**Comparison**:
| Approach | CE acc | Mode collapse |
|----------|--------|---------------|
| Pixel MSE/CE/Weighted (all) | ~5% | ALL collapsed |
| Diffusion N=10 K=4 (no aux CE) | 5% | NO |
| Diffusion N=10 K=4 (with aux CE) | 18-20% | NO |
| **Diffusion N=1 K=5** | **51.6%** | NO |
| GPT char-level baseline (estimated) | ~65-70% | N/A |

**Conclusion of 5.15**: diffusion **structurally solves mode collapse** (a real technical contribution), but **does not solve the info-theoretic limit of parallel decoding**. The image medium adds no information — it only changes the medium.

### 5.16 Final diagnosis after everything

The problem is **NONE of the following**:
- ❌ Pixel-MSE-specific loss landscape → we tried perceptual, OCR, weighted, inverted
- ❌ Pixel-head mode collapse → standalone pretrain works (loss 0.001)
- ❌ Differentiable OCR capacity → pretrain OCR has 100% acc on clean text
- ❌ Parallel decoding alone → N=1 also collapses
- ❌ Space misalignment → adapter didn't help

**Real cause**: **indirect gradients via pixels/OCR/perceptual are substantially weaker than direct CE on token logits**.

GPT with direct CE over 50,257 tokens in 2500 steps: loss 5.02 nats, BPB 1.64. Learns real language.

VEIL with any visual loss in 2500 steps: blob outputs, 7-12% accuracy on individual chars. Does NOT learn useful language.

**The image medium adds optimization difficulty without adding useful capacity**. The linguistic signal must travel through: transformer → blank_hidden → adapter? → pixel_head → image → OCR → char_logits → CE. Each component attenuates the gradient. Direct CE is one step vs ~5 steps with many non-linearities.

This is a **real methodological finding**: for language-modeling training, indirect losses (pixel-based, perceptual, OCR-based) are unviable at this compute budget. The reason is NOT theoretical (information-theoretic argument: the medium can in principle carry the same info), it's practical (optimization with SGD/Adam in 2500 steps).

---

## 6. Consolidated results

### Final loss by approach
```
Direct CE (BPB calculable directly):
  gpt_10m            : 5.02 nats CE → 1.64 BPB ⭐ (quality anchor)
  parallel_n4/5/20   : 7.4-7.7 → ~2.48 BPB (consistent across N)

VEIL pixel-only (BPB via probe):
  veil_n1/5/20 (with/without CNN) : probe 2.56-2.71 BPB

VEIL Image-GPT (pixel CE)  : mode collapse, 0.65 nats/pixel but blob output

VEIL pixel + class weighting (50x): partial mode collapse, plateau 8.7-8.9
VEIL inverted rendering          : partial mode collapse, plateau 7.85

Char-level VEIL + pretrained pixel + alignment (v4):
  pixel MSE 0.97, char CE 3.58 nats
  Visual: only BLANK_0 produces a visible char, BLANK_1-4 collapse

Char-level pixel-head pre-training (standalone, no transformer):
  loss 0.026, samples PERFECTLY LEGIBLE ✅
```

### Pareto verdict

VEIL loses to parallel decoding at every N. Char-level VEIL only manages the first position. **The original "image as medium beats parallel decoding" thesis does not hold at this compute budget.**

---

## 7. Key findings / diagnosis

### 7.1 Pixel loss has trivial minima
- **MSE on pixels [0,1]**: trivial optimum = predict the average (~0.85 gray). Model collapses.
- **Pixel-level CE (256 classes)**: trivial optimum = predict the modal class (255 = white). Model collapses.
- **Class weighting**: breaks the first minimum but the model finds others (generic bands).
- **Background inversion**: same mathematical structure (symmetric problem), doesn't fix it.

### 7.2 The probe didn't converge → BLANK hiddens don't linearly encode tokens
The probe loss bounces between 7-9 nats. Indicates that the BLANK hidden states trained with pixel MSE are NOT linearly separable by token.

### 7.3 End-to-end OCR is 0% accuracy
Tesseract decodes no token correctly. VEIL doesn't produce decodable output.

### 7.4 The CNN refiner does NOT help
pixel_refined ≈ pixel_draft in every experiment. The CNN doesn't correct anything because the transformer's draft is already collapsed.

### 7.5 Parallel decoding consistent across N
parallel_n4=2.49, parallel_n5=2.47, parallel_n20=2.48 — almost identical. Suggests parallel decoding without verification has a quality plateau independent of N at this compute.

### 7.6 Supervised pre-training WORKS — the problem is end-to-end
Char-level pre-training of the pixel head produces perfectly legible outputs. The bottleneck is the transformer learning to produce the right representations, not the decoder learning to render.

### 7.7 Position decay in char-level VEIL
Only BLANK_0 (closest to context) learns to produce a visible char. BLANK_1-4 collapse. Confirms that the difficulty is parallel prediction at distance, not the image medium itself.

---

## 8. File state at end of session

### On the droplet `/root/veil_code/`:
- `veil/` complete package (includes `data/char_render.py`, `models/veil_char.py`, `models/veil_imagegpt.py`)
- `configs/` 14 yamls (8 originals + 2 N=1 + imagegpt + weighted + inverted + 2 untrained Pareto baselines)
- `checkpoints/` ~13 step00002500 checkpoints (~213-225 MB each) + char_pretrain_n5
- Logs: phase2.log, phase2_pixel.log, phase2_n1.log, imagegpt_n5.log, eval_full.log, weighted.log, inverted_full.log, pretrain_char.log, train_char_v[1-4].log
- `samples/` PNGs from visual inspection of EVERY experiment
- `results/phase2_bpb.csv` with BPB of the 4 baselines

### Locally on Mac `/Users/ikerm/Desktop/VEIL/`:
- `veil_code/` synced source (all changes)
- `veil_model_spec.md` original 3-phase spec
- `EXPERIMENT_LOG.md` THIS DOCUMENT
- `results/` downloaded logs (phase2_bpb.csv, *.log)
- `samples/` downloaded PNGs from EVERY experiment
- `checkpoints/` downloaded checkpoints (some of the latest experiments may be missing — sync before destroying the droplet)

---

## 9. Possible next steps (for a future session)

### 9.1 Root-cause diagnosis

**MSE/L1 doesn't distinguish "similar pixels" from "legible text"**. A blurry image can have very low loss and still be illegible. That's why every member of the pixel-level loss family (MSE, weighted MSE, pixel-CE Image-GPT) collapses to the same point: the blurry average minimizes the metric but produces no distinguishable characters.

### 9.2 Concrete options worth exploring

#### A. **Perceptual loss** ⭐ (probably the highest-impact)
Instead of comparing pixels directly, compare **features** of a pretrained VGG or ResNet. These features encode edges, shapes, textures at a higher level:
```python
# Instead of:
loss = F.mse_loss(pred, target)
# Use:
features_pred = vgg(pred)
features_target = vgg(target)
loss = F.mse_loss(features_pred, features_target)
```

**Why it might fix mode collapse**:
- Pixel MSE: "predict average gray" has very different feature maps from "real letter" in VGG, so loss is high
- VGG was pretrained on ImageNet → understands edges, corners, shape structures
- Standard approach in image generation/super-resolution precisely because pixel MSE produces blurry outputs
- Reference: Johnson et al. "Perceptual Losses for Real-Time Style Transfer and Super-Resolution"

**Estimated implementation**: 2-3 hours of code, ~5-10 min extra training per step (VGG is small).

#### B. **OCR loss** (as evaluation signal, not training)
Pass the generated image through OCR (pytesseract/easyocr) and penalize decoding errors. **Not differentiable**, so it doesn't work for direct training, but useful for:
- Honest end-to-end evaluation
- As reward in some RL/policy-gradient setup (more complex)
- As an early-stopping criterion
Already implemented in `veil/eval/ocr_bpb.py`.

#### C. **Cleaner font rendering**
We currently use DejaVu Sans Mono with anti-aliasing on by default. To reduce the problem space:
- Disable anti-aliasing (`draw.fontmode = "1"` in PIL → binary text)
- Force pure black on pure white (no intermediate gray)
- Eliminate subtle padding between characters
This gives a simpler dataset → the model learns sharper patterns.

#### D. **Increase patch resolution**
Currently CHAR_W=16, CHAR_H=32 → 512 pixels per character. Relatively small for letter detail.
- Bump to CHAR_W=32, CHAR_H=64 → 2048 pixels/char (4x more shape space)
- Tradeoff: bigger image = more memory, heavier pixel head
- Probability of helping: medium (more pixels allows more detail but also more noise)

### 9.3 Recommended plan for a future session

**Priority order** (highest probability of success first):

1. **Perceptual loss + VGG features** (most promising). Implement and test first.
2. **Combine perceptual + class weighting + frozen pretrained pixel head** (combo solution)
3. **Bump resolution to CHAR_W=32, CHAR_H=64** if perceptual loss shows progress but blurry
4. **Anti-aliasing-free binary rendering** as additional simplification

**If perceptual loss also fails**: the VEIL thesis probably isn't viable at 10M params. Pivot to option E (null-result paper) or close.

### 9.4 Other options that remained pending

#### E. More fundamental pre-training (still valid)
1. Pre-train the transformer on char-level next-token CE before VEIL
2. Frozen transformer + train only BLANK embeddings + alignment
3. Use a pretrained GPT as the base

#### F. Rethink the thesis (alternatives to "image as medium")
1. Speculative decoding with a lightweight verifier (Medusa/EAGLE)
2. MoE for parallel decoding (each BLANK with its expert)
3. Latent diffusion over embeddings

#### G. Null-result paper
"Why pixel-mediated parallel decoding fails": document mode collapse, position decay, attempted mitigations. **Honest contribution to the literature.**

#### H. Close VEIL
The experimental signal suggests the original thesis is unviable at this compute. Apply the lessons to another problem.

---

## 10. Reference commands

### SSH to the droplet
```bash
ssh root@<DROPLET_IP>
cd /root/veil_code
```

### Download everything from the droplet (BEFORE shutting it down)
```bash
scp -r root@<DROPLET_IP>:/root/veil_code/checkpoints /Users/ikerm/Desktop/VEIL/
scp -r root@<DROPLET_IP>:/root/veil_code/samples /Users/ikerm/Desktop/VEIL/
scp -r root@<DROPLET_IP>:/root/veil_code/results /Users/ikerm/Desktop/VEIL/results/
scp 'root@<DROPLET_IP>:/root/veil_code/*.log' /Users/ikerm/Desktop/VEIL/results/
```

### Shutting down the droplet ⚠️
**IMPORTANT**: the droplet bills while it's on (~$2-3/h MI300X).
Shut down at https://amd.digitalocean.com/gpus/ — "Power Off" or "Destroy" button (destroy = wipes everything).

If you only "Power Off": billing reduced but not zero. **Destroy** zeros billing but you lose everything on disk.
Recommendation: download via scp first, then destroy.

---

## 11. Documented design decisions

Already covered in `veil_model_spec.md`. Summary:
- **N=20 are BPE tokens** (not chars). Fixed canvas, the model learns to pad.
- **Wall-clock tokens/sec is the primary speed metric** for Pareto.
- **Dual head (pixel + vocab CE)** was justified but **failed experimentally**.
- **CNN with FiLM from BLANK hidden states** (not from previous context).
- **Scheduled sampling** in the last 20% (not implemented in current code).

---

## 12. Lessons learned

1. **Pixel reconstruction losses are tricky**: MSE → mean. Pixel-level CE → modal class. Class weighting alleviates but doesn't eliminate local trivial minima.

2. **Generating images from text is hard to learn from scratch**: without explicit visual priors, the model doesn't learn glyphs at 10M params + 2500 steps.

3. **Supervised pre-training WORKS**: with char-level + supervised target, the pixel head learns glyphs in 1 minute. The architecture isn't the problem; the problem is the difficulty of end-to-end with parallel decoding.

4. **Position-dependent collapse**: in char-level VEIL with alignment, BLANK_0 learns, BLANK_1-4 collapse. Confirms the difficulty is distant parallel prediction, not the image medium.

5. **Probe-BPB is informative when it converges**, but its non-convergence IS information: it indicates that internal representations are not linearly extractable.

6. **Visual inspection is critical**: if the images don't look like text, OCR-BPB will be 0% with no new information.

7. **Dominant-scale CE destroys auxiliary losses**: if components have 100x different scales, the small one is invisible.

8. **ROCm requires fp32 for many ops**: bf16 + CNN + repeat_interleave on MI300X causes memory faults.

9. **Scale mismatch in pre-training transfer**: if pretrain uses embeds with std=0.02 and the main model has LN with std=1, the pretrained component sees out-of-distribution inputs. ALWAYS verify the input scale when transferring components.

10. **The Phase 2 gate was correct**: if VEIL doesn't beat parallel decoding at 10M, scaling makes no sense. It saved the Phase 3 compute.

11. **Char-level destroys the Pareto argument**: while it reduces complexity, "each slot = 1 char" is essentially parallel decoding. Useful as a pipeline sanity check, not as the paper thesis.

12. **Mode collapse is not a bug, it's a feature of the loss landscape**: it is NOT an implementation problem to be patched. It's structural: the combination of random transformer optimization + image decoder + MSE/CE pixel supervision finds local minima that don't encode discrete information.

13. **Pixel-level losses (MSE, L1, pixel CE) are inherently weak for text**: they capture pixel-by-pixel similarity but not visual structure. A blurry image can have perfect loss and be illegible. **For text/images with semantic structure, use perceptual losses (VGG features) or combined losses**. This has been known in image generation/super-resolution since 2016 (Johnson et al.) — and we rediscovered it the hard way.

14. **Pick the right loss before the right architecture**: we spent 8 hours optimizing architectures (CNN, alignment, frozen pretrained, char-level) when the root problem was the loss. Lesson: for visual generation tasks, the choice of loss matters more than the choice of architecture.

15. **But perceptual and OCR losses aren't the answer either**: we tried them. Updated lesson: **indirect losses are weak for transformer training in language modeling, regardless of which specific loss you pick**. Direct CE over token logits is the only one that trains well with SGD/Adam at a reasonable compute budget.

16. **No patch fixes VEIL in its original form**: we tried pixel MSE, pixel CE, weighted, inverted, perceptual, OCR loss, alignment, adapter. ALL reach the same point (mode collapse + low accuracy). This is strong evidence that the original "image as medium for training" idea is not viable at this compute. **There's no further experiment to try — the answer is structural**.

17. **The viable paper is null-result + analysis of why it fails**: we have exhaustive evidence that multiple mainstream approaches (perceptual, differentiable OCR, adapter) DON'T resolve the problem. That's an honest paper. Workshops like NeurIPS Robustness, ICLR Tiny Papers accept these.

18. **The key to reviving VEIL in V2**: would require (a) far more compute (50-100x), or (b) rethinking the medium (not rendered image — perhaps continuous embeddings, latent diffusion), or (c) abandoning the thesis and applying the lessons to another problem.

---

## 13. Key files for future reference

**To understand what was done**:
- `EXPERIMENT_LOG.md` (this doc)
- `veil_model_spec.md` (original spec)

**To reproduce results**:
- `veil_code/` complete package
- `veil_code/configs/*.yaml` all configurations tested
- `veil_code/scripts/pretrain_pixel_char.py` the ONLY experiment that clearly worked
- `veil_code/samples/char_pretrain_n5_step00002500.png` evidence the pixel head works standalone

**To inspect visually**:
- `samples/veil_10m_n20.png` — original mode collapse with repeated "ã"
- `samples/char_pretrain_n5_step00002500.png` — SUCCESSFUL pre-train
- `samples/veil_char_v4.png` — char-level VEIL with BLANK_0 working, BLANK_1-4 collapsed

---

## 14. Final reminder

⚠️ **SHUT DOWN THE DROPLET**: https://amd.digitalocean.com/gpus/

Before shutting down:
1. Verify you have everything you want locally (`/Users/ikerm/Desktop/VEIL/`)
2. If you don't plan to continue: "Destroy" the droplet (zeros billing)
3. If you plan to continue later: "Power Off" (reduced billing) or take a snapshot

Total compute spent in this session was probably ~$8-15.

**Honest conclusion**: VEIL as a thesis does not hold at this compute. The project can pivot (options B, C) or close (option D). If you come back, supervised pre-training of the pixel head is a demonstrated success and stands as a contribution, but the full end-to-end design needs to be rethought.
