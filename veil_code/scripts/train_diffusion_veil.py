"""VEIL Diffusion: spatial diffusion + parallel decoding char-level.

Architecture:
  context tokens -> transformer -> blank_hiddens (B, N, hidden)
  noisy_image (B, 1, H, W*N) -> UNet conditioned on blank_hiddens, t -> predicted noise

Training: noise prediction MSE (estándar DDPM).
Inference: DDIM K=4 steps.

Smoke test: N=10, 2500 steps (~3-5 min en MI300X).
Generates samples PNG cada 500 steps para inspección visual.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.data.char_render import (
    FineWebCharBlockDataset, collate_char_blocks,
    CHAR_VOCAB, CHAR_W, CHAR_H,
)
from veil.models.transformer import TransformerWithBlanks


# === Config ===
N_BLANKS = 10
CONTEXT_LEN = 256
HIDDEN = 256
LAYERS = 6
HEADS = 8
FFN = 1024
BATCH = 64
STEPS = 25000
WARMUP = 500
LR = 6e-4
WEIGHT_DECAY = 0.1

# Diffusion
T_TRAIN = 1000
K_INFER = 4
LOG_EVERY = 25
CKPT_EVERY = 5000
RUN_NAME = 'diffusion_veil_n10_long'
LAMBDA_CE = 0.5  # CE auxiliar sobre blank_hiddens para forzar conditioning útil


def cosine_beta_schedule(T, s=0.008):
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.999)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        emb = math.log(10000) / max(1, half - 1)
        emb = torch.exp(torch.arange(half, device=x.device) * -emb)
        emb = x[:, None].float() * emb[None]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class FiLMResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, cond_ch=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.cond_proj = nn.Conv2d(cond_ch, out_ch * 2, 1) if cond_ch else None
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb, cond=None):
        h = self.gn1(self.conv1(x))
        h = h + self.time_mlp(F.gelu(t_emb))[:, :, None, None]
        h = F.gelu(h)
        h = self.gn2(self.conv2(h))
        if cond is not None and self.cond_proj is not None:
            gb = self.cond_proj(cond)
            gamma, beta = gb.chunk(2, dim=1)
            h = h * (1 + gamma) + beta
        return F.gelu(h + self.skip(x))


class DiffusionUNet(nn.Module):
    """Small UNet 32x160 -> 8x40 -> 32x160 con FiLM desde blank hidden states."""

    def __init__(self, n_blanks: int, hidden_size: int, base: int = 32):
        super().__init__()
        self.n_blanks = n_blanks
        self.hidden_size = hidden_size
        time_dim = base * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        c = base
        self.in_conv = nn.Conv2d(1, c, 3, padding=1)
        self.down1 = FiLMResBlock(c, c * 2, time_dim)
        self.pool1 = nn.AvgPool2d(2)
        self.down2 = FiLMResBlock(c * 2, c * 4, time_dim)
        self.pool2 = nn.AvgPool2d(2)
        self.mid = FiLMResBlock(c * 4, c * 4, time_dim, cond_ch=hidden_size)
        self.up1_conv = FiLMResBlock(c * 4 + c * 4, c * 2, time_dim)
        self.up2_conv = FiLMResBlock(c * 2 + c * 2, c, time_dim)
        self.out_conv = nn.Conv2d(c, 1, 3, padding=1)

    def forward(self, x, t, blank_hiddens):
        t_emb = self.time_mlp(t)
        B, N, H = blank_hiddens.shape

        h0 = self.in_conv(x)
        h1 = self.down1(h0, t_emb)
        h1p = self.pool1(h1)
        h2 = self.down2(h1p, t_emb)
        h2p = self.pool2(h2)

        Hf, Wf = h2p.shape[-2], h2p.shape[-1]
        slot_w = Wf // N
        cond = blank_hiddens.transpose(1, 2)
        cond = cond.repeat_interleave(slot_w, dim=2)
        cond = cond.unsqueeze(2).expand(-1, -1, Hf, -1)

        m = self.mid(h2p, t_emb, cond=cond)
        u1 = F.interpolate(m, scale_factor=2, mode='bilinear', align_corners=False)
        u1 = self.up1_conv(torch.cat([u1, h2], 1), t_emb)
        u2 = F.interpolate(u1, scale_factor=2, mode='bilinear', align_corners=False)
        u2 = self.up2_conv(torch.cat([u2, h1], 1), t_emb)
        return self.out_conv(u2)


class DiffusionVEIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = TransformerWithBlanks(
            vocab_size=CHAR_VOCAB,
            context_len=CONTEXT_LEN, n_blanks=N_BLANKS,
            n_layers=LAYERS, hidden_size=HIDDEN,
            n_heads=HEADS, ffn_dim=FFN,
        )
        self.unet = DiffusionUNet(N_BLANKS, HIDDEN)
        self.vocab_head = nn.Linear(HIDDEN, CHAR_VOCAB, bias=False)
        self.vocab_head.weight = self.transformer.tok_embed.weight

    def predict_noise(self, ctx, x_noisy, t):
        blank_h = self.transformer(ctx)
        return self.unet(x_noisy, t, blank_h)

    def predict_noise_and_chars(self, ctx, x_noisy, t):
        blank_h = self.transformer(ctx)
        eps = self.unet(x_noisy, t, blank_h)
        char_logits = self.vocab_head(blank_h)
        return eps, char_logits, blank_h

    def num_params(self):
        return {
            'transformer': sum(p.numel() for p in self.transformer.parameters()),
            'unet': sum(p.numel() for p in self.unet.parameters()),
            'total': sum(p.numel() for p in self.parameters()),
        }


@torch.no_grad()
def ddim_sample(model, ctx, n_steps, schedule, device):
    """DDIM sampling: K_INFER pasos uniformes desde T-1 hasta 0."""
    B = ctx.shape[0]
    T = schedule['T']
    alphas_cumprod = schedule['alphas_cumprod']

    step_ids = torch.linspace(T - 1, 0, n_steps + 1).long().to(device)

    x = torch.randn(B, 1, CHAR_H, N_BLANKS * CHAR_W, device=device)
    for i in range(n_steps):
        t = step_ids[i].expand(B)
        t_next = step_ids[i + 1]
        a_t = alphas_cumprod[t].view(-1, 1, 1, 1)
        a_next = alphas_cumprod[t_next].view(-1, 1, 1, 1) if t_next >= 0 else torch.ones_like(a_t)

        eps_hat = model.predict_noise(ctx, x, t)
        x0_pred = (x - torch.sqrt(1 - a_t) * eps_hat) / torch.sqrt(a_t)
        x0_pred = x0_pred.clamp(-1, 1)

        x = torch.sqrt(a_next) * x0_pred + torch.sqrt(1 - a_next) * eps_hat

    return ((x + 1) / 2).clamp(0, 1)


def dump_samples(model, schedule, device, out_path):
    model.eval()
    ds = FineWebCharBlockDataset(n=N_BLANKS, context_len=CONTEXT_LEN, seed=42 + 11111)
    loader = DataLoader(ds, batch_size=4, collate_fn=collate_char_blocks)
    batch = next(iter(loader))
    ctx = batch['context_ids'].to(device)
    target_img = batch['target_image']
    target_ids = batch['target_ids']

    pred_img = ddim_sample(model, ctx, K_INFER, schedule, device).cpu()

    H, W = target_img.shape[2], target_img.shape[3]
    canvas = np.full((H * 2 * 4 + 4 * 3, W), 200, dtype=np.uint8)
    rows = []
    for i in range(4):
        y0 = i * (2 * H + 4)
        canvas[y0:y0 + H, :] = (target_img[i, 0].numpy() * 255).astype(np.uint8)
        canvas[y0 + H:y0 + 2 * H, :] = (pred_img[i, 0].numpy() * 255).astype(np.uint8)
        text = ''.join(chr(t) if 32 <= t < 127 else '.' for t in target_ids[i].tolist())
        rows.append(text)

    Image.fromarray(canvas, 'L').save(out_path)
    model.train()
    return rows


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    samples_dir = Path('/root/veil_code/samples')
    samples_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path('/root/veil_code/checkpoints')
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = DiffusionVEIL().to(device)
    print('Params:', {k: f'{v/1e6:.2f}M' for k, v in model.num_params().items()}, flush=True)

    betas = cosine_beta_schedule(T_TRAIN).to(device)
    alphas = 1 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    schedule = {'T': T_TRAIN, 'betas': betas, 'alphas': alphas, 'alphas_cumprod': alphas_cumprod}

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)

    def lr_lambda(step):
        if step < WARMUP:
            return step / max(1, WARMUP)
        progress = (step - WARMUP) / max(1, STEPS - WARMUP)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_lambda)

    ds = FineWebCharBlockDataset(n=N_BLANKS, context_len=CONTEXT_LEN, seed=42)
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=collate_char_blocks, num_workers=0)
    iterator = iter(loader)

    model.train()
    t0 = time.time()
    for step in range(1, STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)

        ctx = batch['context_ids'].to(device)
        target_ids = batch['target_ids'].to(device)
        target_img = batch['target_image'].to(device)
        x_clean = target_img * 2.0 - 1.0  # rescale to [-1, 1]

        B = ctx.shape[0]
        t = torch.randint(0, T_TRAIN, (B,), device=device)
        a_t = alphas_cumprod[t].view(-1, 1, 1, 1)
        noise = torch.randn_like(x_clean)
        x_noisy = torch.sqrt(a_t) * x_clean + torch.sqrt(1 - a_t) * noise

        eps_hat, char_logits, _ = model.predict_noise_and_chars(ctx, x_noisy, t)
        noise_loss = F.mse_loss(eps_hat, noise)
        Bb, Nb, V = char_logits.shape
        ce_loss = F.cross_entropy(char_logits.reshape(Bb * Nb, V), target_ids.reshape(Bb * Nb))
        loss = noise_loss + LAMBDA_CE * ce_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % LOG_EVERY == 0:
            elapsed = time.time() - t0
            sps = LOG_EVERY / elapsed
            t0 = time.time()
            with torch.no_grad():
                ce_acc = (char_logits.argmax(-1) == target_ids).float().mean().item()
            print(f'step {step}/{STEPS} | total {loss.item():.4f} | noise {noise_loss.item():.4f} | ce {ce_loss.item():.4f} (acc {ce_acc:.3f}) | sps {sps:.2f}', flush=True)

        if step % CKPT_EVERY == 0 or step == STEPS:
            ckpt_path = ckpt_dir / f'{RUN_NAME}_step{step:08d}.pt'
            torch.save({'model': model.state_dict(), 'step': step}, ckpt_path)
            sample_path = samples_dir / f'{RUN_NAME}_step{step:08d}.png'
            texts = dump_samples(model, schedule, device, sample_path)
            print(f'saved {ckpt_path.name} | targets: {texts}', flush=True)

    print('Training complete.')


if __name__ == '__main__':
    main()
