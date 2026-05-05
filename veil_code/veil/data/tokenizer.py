"""Wrapper minimal sobre el tokenizer GPT-2 BPE."""
from functools import lru_cache
from transformers import GPT2TokenizerFast


@lru_cache(maxsize=1)
def get_tokenizer() -> GPT2TokenizerFast:
    tok = GPT2TokenizerFast.from_pretrained('gpt2')
    tok.pad_token = tok.eos_token
    return tok


VOCAB_SIZE = 50257
EOS_TOKEN_ID = 50256


def encode(text: str) -> list[int]:
    return get_tokenizer().encode(text)


def decode(ids: list[int]) -> str:
    return get_tokenizer().decode(ids, skip_special_tokens=False)
