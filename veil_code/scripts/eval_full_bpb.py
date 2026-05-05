"""Eval completo de Phase 2: BPB para los 10 modelos.

- GPT y parallel: BPB directo via vocab_logits (CE-based)
- VEIL pixel-only: probe-BPB (linear probe sobre BLANK hiddens) + OCR-BPB (end-to-end via Tesseract)

Genera CSV con todos los resultados.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.config import load_config
from veil.eval.bpb import compute_bpb
from veil.eval.probe_bpb import compute_probe_bpb
from veil.eval.ocr_bpb import compute_ocr_bpb


PHASE2_CONFIGS_DIRECT = [
    'configs/gpt_10m.yaml',
    'configs/parallel_10m_n4.yaml',
    'configs/parallel_10m_n5.yaml',
    'configs/parallel_10m_n20.yaml',
]

PHASE2_CONFIGS_VEIL = [
    'configs/veil_10m_n1_nocnn.yaml',
    'configs/veil_10m_n1.yaml',
    'configs/veil_10m_n5_nocnn.yaml',
    'configs/veil_10m_n5.yaml',
    'configs/veil_10m_n20_nocnn.yaml',
    'configs/veil_10m_n20.yaml',
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default='results/phase2_bpb.csv')
    parser.add_argument('--max_bpb_batches', type=int, default=100)
    parser.add_argument('--max_ocr_batches', type=int, default=30)
    parser.add_argument('--skip_ocr', action='store_true', help='Solo probe-BPB (saltar OCR)')
    args = parser.parse_args()

    rows = []

    print('=' * 60)
    print('PARTE 1: BPB directo para GPT y parallel (CE-based)')
    print('=' * 60)
    for cfg_path in PHASE2_CONFIGS_DIRECT:
        cfg = load_config(ROOT / cfg_path)
        try:
            r = compute_bpb(cfg, max_batches=args.max_bpb_batches)
            r['method'] = 'direct_ce'
            rows.append(r)
            print(f'\n{cfg.config_name}: BPB={r["bpb"]:.4f} | bits/tok={r["bits_per_token"]:.4f}')
        except Exception as e:
            print(f'FAIL {cfg.config_name}: {e}')
            import traceback; traceback.print_exc()

    print('\n' + '=' * 60)
    print('PARTE 2: Probe-BPB para VEIL (linear probe sobre BLANK hiddens)')
    print('=' * 60)
    for cfg_path in PHASE2_CONFIGS_VEIL:
        cfg = load_config(ROOT / cfg_path)
        try:
            r = compute_probe_bpb(cfg, max_batches=args.max_bpb_batches)
            rows.append(r)
            print(f'\n{cfg.config_name} (probe): BPB={r["bpb"]:.4f} | bits/tok={r["bits_per_token"]:.4f}')
        except Exception as e:
            print(f'FAIL probe {cfg.config_name}: {e}')
            import traceback; traceback.print_exc()

    if not args.skip_ocr:
        print('\n' + '=' * 60)
        print('PARTE 3: OCR-BPB para VEIL (end-to-end via Tesseract)')
        print('=' * 60)
        for cfg_path in PHASE2_CONFIGS_VEIL:
            cfg = load_config(ROOT / cfg_path)
            try:
                r = compute_ocr_bpb(cfg, max_batches=args.max_ocr_batches)
                rows.append(r)
                print(f'\n{cfg.config_name} (ocr): BPB={r["bpb"]:.4f} | acc={r["token_accuracy"]:.3f}')
            except Exception as e:
                print(f'FAIL ocr {cfg.config_name}: {e}')
                import traceback; traceback.print_exc()

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ['config', 'method', 'tokens', 'bytes', 'bits_per_token', 'bpb', 'token_accuracy']
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nResultados guardados en {out_path}')


if __name__ == '__main__':
    main()
