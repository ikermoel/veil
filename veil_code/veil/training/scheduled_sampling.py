"""Scheduled sampling para el último 20% del training.

En esa fase, con probabilidad p_ss creciente, el contexto que ve el modelo
durante training se sustituye por la salida del propio modelo pasada por OCR.

Implementación práctica: por simplicidad y costo, en V1 usamos un noise model
sintético que simula errores típicos de OCR (caracteres confundidos). En V2
sustituir por OCR real con caché.
"""
import random


SS_START_FRAC = 0.8
SS_MAX_PROB = 0.5

OCR_CONFUSIONS = {
    'l': ['1', 'I'], 'I': ['l', '1'], '1': ['l', 'I'],
    'O': ['0'], '0': ['O'],
    'S': ['5'], '5': ['S'],
    'B': ['8'], '8': ['B'],
    'rn': ['m'], 'm': ['rn'],
    'cl': ['d'], 'd': ['cl'],
}


def current_ss_probability(step: int, total_steps: int) -> float:
    """Probabilidad de scheduled sampling en este step. Linear ramp en último 20%."""
    start = SS_START_FRAC * total_steps
    if step < start:
        return 0.0
    progress = (step - start) / (total_steps - start + 1e-9)
    return min(SS_MAX_PROB, SS_MAX_PROB * progress)


def corrupt_text_with_ocr_noise(text: str, error_rate: float, rng: random.Random) -> str:
    """Modelo de ruido sintético. Sustituye chars con confusions OCR comunes."""
    if error_rate <= 0:
        return text
    out = []
    i = 0
    while i < len(text):
        consumed = False
        for src, candidates in OCR_CONFUSIONS.items():
            if text[i : i + len(src)] == src and rng.random() < error_rate:
                out.append(rng.choice(candidates))
                i += len(src)
                consumed = True
                break
        if not consumed:
            out.append(text[i])
            i += 1
    return ''.join(out)
