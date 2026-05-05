"""Genera la tabla del experimento 4.4.0: BPB y tokens/sec wall-clock para las 8 configs.

Uso:
    python -m scripts.eval_table --configs configs/*_1m*.yaml --out results/phase1.csv
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.config import load_config
from veil.eval.bpb import compute_bpb
from veil.eval.throughput import measure_throughput


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--configs', nargs='+', required=True, help='Globs o paths de YAMLs')
    parser.add_argument('--out', type=str, default='results/eval_table.csv')
    parser.add_argument('--max_bpb_batches', type=int, default=200)
    parser.add_argument('--throughput_tokens', type=int, default=512)
    parser.add_argument('--no_ocr', action='store_true', help='Saltar OCR en throughput de VEIL')
    args = parser.parse_args()

    paths = []
    for p in args.configs:
        paths.extend(glob.glob(p))
    paths = sorted(set(paths))
    print(f'Evaluando {len(paths)} configs')

    rows = []
    for cfg_path in paths:
        cfg = load_config(cfg_path)
        print(f'\n--- {cfg.config_name} ---')
        try:
            bpb_result = compute_bpb(cfg, max_batches=args.max_bpb_batches)
            tp_result = measure_throughput(
                cfg,
                n_tokens_to_generate=args.throughput_tokens,
                use_ocr=not args.no_ocr,
            )
            rows.append({
                'config': cfg.config_name,
                'type': cfg.model.type,
                'n_blanks': cfg.model.get('n_blanks', 1),
                'use_cnn': cfg.model.get('use_cnn', False),
                'bpb': bpb_result['bpb'],
                'bits_per_token': bpb_result['bits_per_token'],
                'tokens_per_sec': tp_result['tokens_per_sec'],
                'avg_inference_time': tp_result['avg_time_sec'],
            })
            print(f'  BPB: {bpb_result["bpb"]:.4f}')
            print(f'  Tokens/sec: {tp_result["tokens_per_sec"]:.2f}')
        except Exception as e:
            print(f'  ERROR: {e}')
            rows.append({'config': cfg.config_name, 'error': str(e)})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ['config', 'type', 'n_blanks', 'use_cnn', 'bpb', 'bits_per_token',
                  'tokens_per_sec', 'avg_inference_time', 'error']
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nResultados guardados en {out_path}')


if __name__ == '__main__':
    main()
