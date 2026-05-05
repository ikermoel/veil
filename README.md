# VEIL — Visual Emission Inference Language model

> **TL;DR**: Intentamos reemplazar el vocab head de un LM por una imagen renderizada del texto, decodificada por OCR. Después de ~12 horas de experimentos sistemáticos en una AMD MI300X, la conclusión es que **la arquitectura no funciona** como método competitivo. Pero el camino dejó hallazgos publicables. Este repo documenta todo: la propuesta, el código, los intentos, los resultados y por qué fallaron.

---

## La idea original

Un transformer autoregresivo que en lugar de predecir un token a la vez, predice **N tokens simultáneamente como una imagen renderizada** del texto. Una CNN refina la imagen y un OCR externo la convierte de vuelta a tokens. **Hipótesis**: speedup de ~Nx vs decoding token-por-token, con calidad comparable.

Ver [`veil_model_spec.md`](./veil_model_spec.md) para la especificación arquitectónica completa.

---

## Spoiler: no funcionó

![Accuracy por approach](./figures/fig2_accuracy.png)

Probamos sistemáticamente **10 enfoques** para entrenar VEIL a 10M parámetros con ~30 min de compute cada uno:

- Pixel MSE puro → mode collapse a "glifo gris promedio"
- Pixel CE estilo Image-GPT → mode collapse a "fondo blanco"
- Class weighting (text_weight=20-50) → mode collapse parcial
- Inverted rendering (texto blanco sobre negro) → cajas idénticas por slot
- Perceptual loss con VGG16 → ningún cambio significativo
- OCR loss diferenciable → modelo engaña al OCR sin aprender
- Pre-entrenar pixel head supervisado + alignment → primera posición OK, resto colapsa
- Adapter MLP entre transformer y pixel head → empeoró
- **Diffusion + CE auxiliar** → resuelve mode collapse pero no supera baselines
- Diffusion N=1 (sin paralelismo) → 52% acc, todavía debajo de char-GPT

---

## El diagnóstico real

![Pareto frontier](./figures/fig3_pareto.png)

Hay **dos problemas estructurales** distintos:

**1. Mode collapse en pixel reconstruction**
Cualquier loss pixel-based (MSE, CE, weighted, perceptual) tiene un mínimo trivial: predecir el promedio. El modelo se queda ahí sin aprender a renderizar caracteres específicos.

✅ **Resuelto con diffusion**: noise prediction tiene gradient signal balanceado por construcción, no hay "promedio" que minimice trivialmente.

**2. Límite info-teórico del parallel decoding**
Predecir N tokens en paralelo dado solo el contexto previo tiene un techo de calidad. BLANK_5 no puede saber qué predijo BLANK_4 sin verifier.

❌ **No resuelto por ningún medium** — la imagen no agrega información que tokens no tengan.

![Evolución](./figures/fig1_evolution.png)

A N=1 (sin paralelismo), diffusion VEIL llega a 52% accuracy. A N=10, plateuea en 19%. La diferencia es exactamente el costo del paralelismo.

---

## Muestras visuales del fracaso (y un éxito parcial)

![Samples](./figures/fig4_samples.png)

De izquierda a derecha:
- **Pixel MSE**: el carácter "ã" repetido 20 veces en cada slot
- **Image-GPT pixel CE**: cajas vacías uniformes
- **Class weighting**: bandas verticales repetidas
- **Inverted**: cajas idénticas por slot
- **Pretrain pixel head supervisado**: 🎯 chars perfectamente legibles (la arquitectura tiene capacidad)
- **Diffusion N=10**: chars distintos por slot, pero contenido random

---

## Lo que aprendimos

1. **Pixel reconstruction loss tiene mínimos triviales atractivos**. Es conocido en image generation desde 2016 (Johnson et al., perceptual losses) — lo redescubrimos por las malas.

2. **Pre-training supervisado funciona**. El pixel head puede aprender a renderizar 128 caracteres en ~1 minuto. La arquitectura tiene capacidad.

3. **End-to-end con losses indirectas (pixel/perceptual/OCR) es estructuralmente más débil que CE directa**. Los gradientes atraviesan más capas no-lineales y se atenúan.

4. **Diffusion sí resuelve el mode collapse** y produce imágenes con estructura real de texto. Pero el límite del parallel decoding sin verifier sigue siendo el mismo.

5. **El paper viable**: "Spatial diffusion for image-mediated language modeling — why mode-collapse-resolution doesn't beat direct cross-entropy". Workshop level.

---

## Estructura del repo

```
VEIL/
├── README.md                    # este archivo
├── veil_model_spec.md           # spec arquitectónica original (con 3 fases)
├── EXPERIMENT_LOG.md            # log completo de TODOS los experimentos
├── figures/                     # gráficas generadas
├── samples/                     # 60+ PNGs documentando outputs visuales
├── results/                     # logs de training y CSVs de eval
├── checkpoints/                 # checkpoints finales (~22-225 MB cada uno)
└── veil_code/                   # código fuente del paquete VEIL
    ├── veil/
    │   ├── data/                # rendering, tokenizer, dataset (BPE + char-level)
    │   ├── models/              # transformer, pixel head, CNN, baselines, diffusion
    │   ├── training/            # losses, scheduled sampling, perceptual, checkpointing
    │   ├── inference/           # OCR (PaddleOCR + Tesseract), generación bloque a bloque
    │   ├── eval/                # BPB (direct CE, probe, OCR-end-to-end)
    │   └── utils/               # detección Colab/RunPod/AMD-DO, configs YAML
    ├── configs/                 # 14+ YAMLs de los experimentos corridos
    ├── scripts/                 # entrenamiento + eval + diffusion + char + OCR loss
    └── notebooks/               # render demo, training, eval table
```

---

## Para reproducir

Hardware usado: **AMD Instinct MI300X** (192 GB HBM3) en AMD DigitalOcean.

```bash
# 1. SSH al droplet AMD MI300X
# 2. Subir veil_code/
# 3. Instalar:
pip install --break-system-packages torch torchvision \
    --index-url https://download.pytorch.org/whl/rocm6.2
pip install --break-system-packages transformers datasets Pillow \
    omegaconf wandb tqdm numpy einops pytesseract
apt-get install -y fonts-dejavu tesseract-ocr

# 4. Correr el experimento que más interesa
python -m scripts.train_diffusion_veil_n1   # el menos malo
python -m scripts.train_diffusion_veil      # N=10, mode collapse resuelto
python -m scripts.train_all_phase2          # los 8 baselines pixel
```

---

## Honesto

Este es un repo de **investigación negativa**. La idea original no se sostuvo, pero:

- Los experimentos están bien diseñados y documentados
- El código corre y es reproducible
- Hay diagnóstico claro de POR QUÉ no funciona
- Cualquier persona que tenga la misma idea puede leer este repo y ahorrarse ~$15-25 USD en compute

Si vas a intentar algo similar, **no repitas estos errores**. Si tienes una ruta que sí funciona, abre un issue.

---

## Compute total

- ~12 horas de MI300X
- ~$15-25 USD en AMD DigitalOcean
- 11 modelos entrenados completos
- 60+ samples PNG generados
- 15+ logs de training

Ver [`EXPERIMENT_LOG.md`](./EXPERIMENT_LOG.md) para el detalle granular.
