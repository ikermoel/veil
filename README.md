# VEIL — Visual Emission Inference Language model

> **TL;DR**: We tried replacing the vocab head of a language model with a rendered image of the text, decoded back to tokens via OCR. After ~12 hours of systematic experiments on an AMD MI300X, the conclusion is that **the architecture does not work** as a competitive method. But the journey produced publishable findings. This repo documents everything: the proposal, the code, the attempts, the results, and why they failed.

---

## The original idea

An autoregressive transformer that, instead of predicting one token at a time, predicts **N tokens simultaneously as a rendered image** of the text. A CNN refines the image and an external OCR converts it back to tokens. **Hypothesis**: ~Nx speedup over token-by-token decoding, with comparable quality.

See [`veil_model_spec.md`](./veil_model_spec.md) for the full architectural specification.

---

## Spoiler: it didn't work

![Accuracy by approach](./figures/fig2_accuracy.png)

We systematically tried **10 approaches** to train VEIL at 10M parameters with ~30 min of compute each:

- Pure pixel MSE → mode collapse to "average gray glyph"
- Image-GPT-style pixel CE → mode collapse to "white background"
- Class weighting (text_weight=20-50) → partial mode collapse
- Inverted rendering (white text on black) → identical boxes per slot
- Perceptual loss with VGG16 → no significant change
- Differentiable OCR loss → model fools the OCR without learning
- Supervised pre-training of pixel head + alignment → first position OK, rest collapses
- MLP adapter between transformer and pixel head → made it worse
- **Diffusion + auxiliary CE** → solves mode collapse but doesn't beat baselines
- Diffusion N=1 (no parallelism) → 52% acc, still below char-GPT

---

## The real diagnosis

![Pareto frontier](./figures/fig3_pareto.png)

There are **two distinct structural problems**:

**1. Mode collapse in pixel reconstruction**
Any pixel-based loss (MSE, CE, weighted, perceptual) has a trivial minimum: predict the average. The model gets stuck there and never learns to render specific characters.

✅ **Solved by diffusion**: noise prediction has a balanced gradient signal by construction — there's no "average" that minimizes the objective trivially.

**2. Information-theoretic limit of parallel decoding**
Predicting N tokens in parallel given only the prior context has a quality ceiling. BLANK_5 cannot know what BLANK_4 predicted without a verifier.

❌ **Not solved by any medium** — the image adds no information that tokens don't already have.

![Evolution](./figures/fig1_evolution.png)

At N=1 (no parallelism), diffusion VEIL reaches 52% accuracy. At N=10 it plateaus at 19%. The difference is exactly the cost of parallelism.

---

## Visual samples of the failure (and a partial success)

![Samples](./figures/fig4_samples.png)

From left to right:
- **Pixel MSE**: the character "ã" repeated 20 times across every slot
- **Image-GPT pixel CE**: uniform empty boxes
- **Class weighting**: repeated vertical bands
- **Inverted**: identical boxes per slot
- **Supervised pre-trained pixel head**: 🎯 perfectly legible characters (the architecture has the capacity)
- **Diffusion N=10**: distinct chars per slot, but random content

---

## What we learned

1. **Pixel reconstruction loss has attractive trivial minima**. This has been known in image generation since 2016 (Johnson et al., perceptual losses) — we rediscovered it the hard way.

2. **Supervised pre-training works**. The pixel head can learn to render 128 characters in ~1 minute. The architecture has the capacity.

3. **End-to-end with indirect losses (pixel/perceptual/OCR) is structurally weaker than direct CE**. Gradients pass through more non-linear layers and get attenuated.

4. **Diffusion does solve mode collapse** and produces images with real text structure. But the parallel-decoding-without-verifier limit remains the same.

5. **The publishable paper**: "Spatial diffusion for image-mediated language modeling — why mode-collapse-resolution doesn't beat direct cross-entropy". Workshop level.

---

## Repo structure

```
VEIL/
├── README.md                    # this file
├── veil_model_spec.md           # original architectural spec (with 3-phase plan)
├── EXPERIMENT_LOG.md             # full log of EVERY experiment
├── figures/                      # generated figures
├── samples/                      # 60+ PNGs documenting visual outputs
├── results/                      # training logs and eval CSVs
├── checkpoints/                  # final checkpoints (gitignored — ~22-225 MB each)
└── veil_code/                    # source code of the VEIL package
    ├── veil/
    │   ├── data/                 # rendering, tokenizer, dataset (BPE + char-level)
    │   ├── models/               # transformer, pixel head, CNN, baselines, diffusion
    │   ├── training/             # losses, scheduled sampling, perceptual, checkpointing
    │   ├── inference/            # OCR (PaddleOCR + Tesseract), block-by-block generation
    │   ├── eval/                 # BPB (direct CE, probe, OCR-end-to-end)
    │   └── utils/                # Colab/RunPod/AMD-DO detection, YAML configs
    ├── configs/                  # 14+ YAMLs for the experiments we ran
    ├── scripts/                  # training + eval + diffusion + char + OCR loss
    └── notebooks/                # render demo, training, eval table
```

---

## How to reproduce

Hardware used: **AMD Instinct MI300X** (192 GB HBM3) on AMD DigitalOcean.

```bash
# 1. SSH into AMD MI300X droplet
# 2. Upload veil_code/
# 3. Install:
pip install --break-system-packages torch torchvision \
    --index-url https://download.pytorch.org/whl/rocm6.2
pip install --break-system-packages transformers datasets Pillow \
    omegaconf wandb tqdm numpy einops pytesseract
apt-get install -y fonts-dejavu tesseract-ocr

# 4. Run the experiment of interest
python -m scripts.train_diffusion_veil_n1   # the least bad one
python -m scripts.train_diffusion_veil      # N=10, mode collapse resolved
python -m scripts.train_all_phase2          # the 8 pixel baselines
```

---

## Honest disclosure

This is a **negative-result research repo**. The original idea didn't hold up, but:

- The experiments are well-designed and documented
- The code runs and is reproducible
- There's a clear diagnosis of WHY it doesn't work
- Anyone who has the same idea can read this repo and save themselves ~$15-25 USD in compute

If you're going to try something similar, **don't repeat these mistakes**. If you have a path that does work, open an issue.

---

## Total compute

- ~12 hours on MI300X
- ~$15-25 USD on AMD DigitalOcean
- 11 fully trained models
- 60+ PNG samples generated
- 15+ training logs

See [`EXPERIMENT_LOG.md`](./EXPERIMENT_LOG.md) for the granular breakdown.
