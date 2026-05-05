# VEIL — Visual Emission Inference Language model

Implementación del modelo descrito en `veil_model_spec.md`.

## Estructura

```
veil_code/
├── bootstrap.ipynb              # detecta entorno (Colab/RunPod), instala deps, setea paths
├── requirements.txt
├── pyproject.toml
├── veil/                        # paquete Python
│   ├── data/                    # render, tokenizer, dataset
│   ├── models/                  # transformer + dual head, CNN refiner, baselines
│   ├── training/                # losses, scheduled sampling, checkpointing, loop
│   ├── inference/               # OCR, generación bloque a bloque
│   ├── eval/                    # BPB, throughput
│   └── utils/                   # env detection, config loading
├── configs/                     # 8 YAMLs para Phase 1 (1M)
├── notebooks/                   # orquestación (training, eval, qualitative)
├── scripts/                     # train.py, eval scripts
└── checkpoints/                 # vacío al inicio
```

## Setup en Colab

1. Sube esta carpeta completa a Google Drive en `MyDrive/veil_code`
2. Abre `bootstrap.ipynb` desde Drive y corre todas las celdas
3. Abre `notebooks/02_train.ipynb` y lanza una de las 8 configs

## Setup en RunPod

1. Sube esta carpeta completa a `/workspace/veil_code` (via web upload o `runpodctl send`)
2. Abre `bootstrap.ipynb` y corre todas las celdas
3. Para entrenamiento serio, usa `python -m scripts.train --config configs/<config>.yaml` desde terminal

## Plan experimental (sección 4.4.0 del spec)

**Fase 1 — Colab T4, 1M params, ~2h gratis**: las 8 configs a 1M para gating
**Fase 2 — RunPod A100, 10M params, ~$15-20**: solo si Fase 1 pasa
**Fase 3 — RunPod A100, 50M-100M, ~$50-100**: solo si Fase 2 confirma

Ver `veil_model_spec.md` sección 9 para detalle completo.
