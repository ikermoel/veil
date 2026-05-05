"""Generación bloque a bloque para VEIL y baselines.

VEIL: transformer -> imagen draft -> CNN refiner -> OCR -> retokeniza -> append.
Parallel: transformer -> argmax sobre vocab logits -> append.
GPT: estándar autoregresivo.
"""
import torch

from ..data.tokenizer import get_tokenizer, EOS_TOKEN_ID


@torch.no_grad()
def generate_veil(
    model,
    prompt_ids: list[int],
    n_blocks: int,
    use_ocr: bool = True,
) -> dict:
    """Genera n_blocks bloques con VEIL."""
    from .ocr import ocr_decode

    device = next(model.parameters()).device
    tok = get_tokenizer()
    context_len = model.transformer.context_len
    n = model.n_blanks

    generated_ids: list[int] = list(prompt_ids)
    images = []

    for _ in range(n_blocks):
        ctx = generated_ids[-context_len:]
        if len(ctx) < context_len:
            ctx = [EOS_TOKEN_ID] * (context_len - len(ctx)) + ctx
        ctx_tensor = torch.tensor([ctx], dtype=torch.long, device=device)

        out = model(ctx_tensor)
        img = out.refined_image if out.refined_image is not None else out.draft_image
        images.append(img[0].cpu())

        if use_ocr:
            text = ocr_decode(img[0])
            new_ids = tok.encode(text)[:n]
            if len(new_ids) < n:
                new_ids = new_ids + [EOS_TOKEN_ID] * (n - len(new_ids))
        else:
            assert out.vocab_logits is not None, 'vocab_head requerido si use_ocr=False'
            new_ids = out.vocab_logits[0].argmax(dim=-1).cpu().tolist()

        generated_ids.extend(new_ids)

    return {
        'token_ids': generated_ids,
        'text': tok.decode(generated_ids, skip_special_tokens=False),
        'images': images,
    }


@torch.no_grad()
def generate_parallel(model, prompt_ids: list[int], n_blocks: int) -> dict:
    """Genera con parallel decoding puro (argmax sobre vocab logits)."""
    device = next(model.parameters()).device
    tok = get_tokenizer()
    context_len = model.transformer.context_len
    n = model.n_blanks

    generated_ids = list(prompt_ids)
    for _ in range(n_blocks):
        ctx = generated_ids[-context_len:]
        if len(ctx) < context_len:
            ctx = [EOS_TOKEN_ID] * (context_len - len(ctx)) + ctx
        ctx_tensor = torch.tensor([ctx], dtype=torch.long, device=device)
        out = model(ctx_tensor)
        new_ids = out.vocab_logits[0].argmax(dim=-1).cpu().tolist()
        generated_ids.extend(new_ids)

    return {
        'token_ids': generated_ids,
        'text': tok.decode(generated_ids, skip_special_tokens=False),
    }


@torch.no_grad()
def generate_gpt(model, prompt_ids: list[int], n_tokens: int) -> dict:
    """Genera con GPT estándar (1 token a la vez, argmax)."""
    device = next(model.parameters()).device
    tok = get_tokenizer()
    context_len = model.context_len

    generated_ids = list(prompt_ids)
    for _ in range(n_tokens):
        ctx = generated_ids[-context_len:]
        ctx_tensor = torch.tensor([ctx], dtype=torch.long, device=device)
        out = model(ctx_tensor)
        next_id = out.vocab_logits[0, -1].argmax().item()
        generated_ids.append(next_id)

    return {
        'token_ids': generated_ids,
        'text': tok.decode(generated_ids, skip_special_tokens=False),
    }
