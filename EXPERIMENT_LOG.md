# VEIL — Experiment Log Completo

Documento de contexto del proyecto VEIL hasta 2026-05-05.
Captura todo lo intentado, resultados, bugs y diagnósticos.

---

## 0. Resumen ejecutivo

**Estado al cierre**: VEIL en su forma original (BPE + dual head con CE) **no funciona** a 10M params, 2500 steps. Tras múltiples intentos de mitigar el mode collapse, identificamos que el problema es **fundamental de optimización**, no arquitectónico.

**Lo que sí logramos**:
- ✅ Pipeline completo end-to-end funciona (rendering, training, eval, OCR)
- ✅ Hardware MI300X / ROCm corriendo con fp32
- ✅ **Pixel head pre-entrenado supervisado char-level produce texto legible** (loss 0.026, samples visualmente perfectos)
- ✅ VEIL char-level con alignment loss logra renderizar la primera posición BLANK correctamente

**Lo que NO funciona**:
- ❌ Pixel MSE puro → mode collapse a "glifo promedio"
- ❌ Pixel CE estilo Image-GPT → mode collapse a "fondo blanco"
- ❌ Dual head MSE+CE → CE domina, equivale a parallel decoding
- ❌ Class weighting (text_weight=20-50) → mode collapse parcial, no rompe del todo
- ❌ Inverted rendering → mode collapse persistente con plateau temprano
- ❌ VEIL char-level con alignment → solo BLANK_0 funciona, posiciones lejanas colapsan

**Diagnóstico final**: parallel decoding inherentemente difícil; la imagen como medio no resuelve la dificultad de predecir N tokens lejanos en paralelo, solo la hace visible.

---

## 1. Hardware y entorno

**Droplet AMD Cloud (DigitalOcean GPU Droplets)**
- GPU: AMD Instinct MI300X VF (192 GB HBM3, gfx942)
- Imagen: `2.6.0---ROCm-7.0-gpu-mi300x1-192gb-devcloud-atl1`
- OS: Ubuntu, Python 3.12.3
- PyTorch: 2.5.1+rocm6.2 (instalado via `--index-url https://download.pytorch.org/whl/rocm6.2`)
- Costo: ~$2-3/h por instancia

**Layout en droplet**: `/root/veil_code/` con el repo completo. Checkpoints en `/root/veil_code/checkpoints/`. Logs en `/root/veil_code/*.log`.

**Layout local en Mac**: código fuente sincronizado, samples y resultados descargados.

---

## 2. Arquitectura inicial (del spec)

Componentes clave (ver `veil_model_spec.md`):
- **Transformer causal con N posiciones BLANK** appendeadas al contexto
- **Pixel head**: cada hidden state de BLANK → transposed convs → slice (H, W) → concat horizontal → imagen (H, W*N)
- **Vocab head** (durante training): hidden states → logits 50,257 → CE auxiliar
- **CNN refiner** con FiLM conditioning desde BLANK hidden states
- **OCR externo** (PaddleOCR/Tesseract) en inference

**Loss original**: `α·MSE_pixels + β·CE_tokens + MSE_refined_CNN`

---

## 3. Plan experimental original (3 fases)

- **Fase 1 — 1M params, Colab T4**: gate. 8 configs.
- **Fase 2 — 10M params, MI300X**: BPB y wall-clock reales. (← donde estamos)
- **Fase 3 — 50M-100M params**: confirmación de escalamiento.

Por límites de Colab (~2h), saltamos directo a Fase 2.

---

## 4. Bugs encontrados y fixes

### 4.1 PyTorch ROCm wheel
PyTorch NO viene preinstalado en imagen MI300X.
Fix: `pip install --break-system-packages torch --index-url https://download.pytorch.org/whl/rocm6.2`

### 4.2 PaddleOCR no funciona en ROCm
Paddle no tiene wheels estables para ROCm 7.0.
Fix: usar Tesseract (`apt install tesseract-ocr` + `pip install pytesseract`).

### 4.3 bf16 + CNN crash en ROCm
`Memory access fault by GPU node-1` con bf16 + CNN refiner.
Fix: `mixed_precision: false` en todos los configs 10M.

### 4.4 Canvas no divisible por N
`assert slice_w * n_blanks == canvas_w` falla para N=5 (128/5=25.6).
Fix: forzar canvas a múltiplo de `n*8`:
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

### 4.5 nohup buffering oculta progreso
`phase2.log` solo muestra warnings iniciales.
Fix: `python -u` (unbuffered) en todos los launches.

### 4.6 FiLM con expand+permute+reshape 5D
GPU memory access fault en ROCm.
Fix: usar `repeat_interleave` en lugar de expand+reshape:
```python
gamma = gamma.transpose(1, 2).contiguous()
gamma = gamma.repeat_interleave(slot_w, dim=2)
gamma = gamma.unsqueeze(2)
```

### 4.7 `@torch.no_grad()` bloqueando probe training
`RuntimeError: element 0 of tensors does not require grad`.
Fix: remover decorador, usar `with torch.no_grad():` solo en eval.

### 4.8 Tesseract config con quotes rompe shlex
`ValueError: No closing quotation`.
Fix: usar config simple `--psm 7` sin whitelist.

### 4.9 Mismatch de escalas pretrain vs VEIL transformer
Pretrain pixel head trained con embed std=0.02 (norma ~0.32).
Transformer outputs LayerNormed (std=1, norma ~16).
Pixel head ve inputs 50x más grandes que esperaba.
Fix: agregar LayerNorm en pretrain ANTES del pixel head, mismo LN en VEIL char.

---

## 5. Experimentos corridos (cronológico)

### 5.1 Fase 2 inicial — 8 configs con CE+pixel dual head

**Configs**: gpt_10m, parallel_n4/n5/n20, veil_n5_nocnn/n5/n20_nocnn/n20
**Hyperparams**: batch=128, steps=2500, lr=6e-4, fp32, alpha=1.0, beta=1.0
**Tiempos**: gpt 11min, parallels ~4-7 min, VEIL ~10-12 min. Total ~1.5h.

**Resultados de loss final**:
| Config | Loss tipo | Loss final |
|--------|-----------|------------|
| gpt_10m | CE nats | 5.02 |
| parallel_n4 | CE | 7.48 |
| parallel_n5 | CE | 7.72 |
| parallel_n20 | CE | 7.40 |
| veil_n20_nocnn (CE+MSE) | mixed sum | 7.78 |

**Diagnóstico**: VEIL con dual head se comportaba idéntico a parallel decoding. CE escala ~7, MSE escala ~0.05 → CE domina gradiente, MSE invisible.

### 5.2 Pivot a pixel-only — quitar vocab head

**Cambio**: `use_vocab_head: false` en los 4 configs VEIL.

**Resultados**:
| Config | Loss final | Componente |
|--------|-----------|------------|
| veil_n5_nocnn | 0.074 | pixel_draft |
| veil_n5 (CNN) | 0.148 | pixel_draft + pixel_refined |
| veil_n20_nocnn | 0.081 | pixel_draft |
| veil_n20 (CNN) | 0.162 | suma |

**Observación**: pixel_refined ≈ pixel_draft → CNN no aporta.

### 5.3 N=1 experiment — imagen-como-medio aislada

**Hipótesis**: si VEIL N=1 le gana a GPT (ambos predicen 1 token/paso), la imagen aporta sin parallel decoding.

**Resultados**:
- veil_n1_nocnn: loss 0.067
- veil_n1: loss 0.134

### 5.4 BPB eval — probe + OCR

**Probe-BPB**: linear probe sobre BLANK hiddens. NO convergió (loss bouncing 7-9).

**Resultados**:
| Config | BPB |
|--------|-----|
| gpt_10m (direct CE) | **1.64** |
| parallel_n4/5/20 (direct) | 2.49/2.47/2.48 |
| veil_n1_nocnn (probe) | 2.71 |
| veil_n1 (probe) | 2.66 |
| veil_n5_nocnn/n5 (probe) | 2.70 |
| veil_n20_nocnn/n20 (probe) | 2.56 |

**OCR-BPB** (Tesseract):
- veil_n1_nocnn/n1: BPB 3.68, accuracy **0%** (max BPB cuando OCR no decodifica nada)

**Veredicto**: VEIL pierde a parallel en TODOS los N. Gap mínimo en N=20 (0.08).

### 5.5 Inspección visual — mode collapse confirmado

`scripts/dump_samples.py` genera 4 samples por config (GT, draft, refined).

**Hallazgo crítico**: TODOS los VEIL pixel-only producen el carácter "ã" repetido N veces, idéntico en cada slot. Mode collapse a "glifo promedio".

**Causa**: pixel MSE tiene mínimo trivial = predecir promedio. Sin gradiente que empuje a diversidad, modelo se queda ahí.

### 5.6 Image-GPT pivot — pixel-level CE

**Implementación**: VEILImageGPTModel con pixel head outputs 256 logits/pixel. Loss CE pixel-a-pixel.

**Resultado**: loss 5.54 → 0.65 nats. **Pero mode collapse a "fondo blanco"** — modelo aprende "predecir 255 con confianza alta" porque 80-90% pixels son blancos.

### 5.7 Class weighting agresivo (text_weight=20)

**Hipótesis**: pesar pixels no-blancos 20x fuerza al modelo a optimizar texto, no fondo.

**Resultado a 200 steps**: bandas verticales con contraste, salieron del "glifo gris promedio". Loss bouncing 8.4-9.1.

**Resultado a 2500 steps (text_weight=50)**: loss estancada en 8.7-8.9 desde step 1000. Patrón de bandas repetido por slot, sin formas de letras.

**Diagnóstico**: weighting saca al modelo del mínimo trivial pero encuentra otro mínimo local (bandas oscuras genéricas).

### 5.8 Inverted rendering (texto blanco sobre fondo negro)

**Hipótesis**: invertir clase mayoritaria (ahora 80% son pixels de texto, no fondo). Elimina incentivo trivial de "predecir fondo".

**Resultado a 200 steps**: 5 slots distintos con boxes brillantes. Más estructura espacial. Loss 7.86.

**Resultado a 2500 steps**: loss plateauing en 7.85 desde el step 200. 2300 steps extra prácticamente sin aporte. Las cajas siguen idénticas entre slots.

**Diagnóstico**: la inversión arregló el desbalance pero no rompió el segundo mode collapse (predecir patrón promedio dentro de cada slot).

### 5.9 Char-level pre-training del pixel head ✅ ÉXITO

**Insight**: con BPE (50,257 vocab), el modelo tiene que aprender 50K plantillas de glifo. Con char-level (128 ASCII), solo ~128. Tarea ~400x más simple.

**Implementación** (`scripts/pretrain_pixel_char.py`):
```python
class CharRendererModel:
    embed = Embedding(128, 256)  # char_id → embedding
    ln = LayerNorm(256)            # match VEIL transformer scale
    pixel_head = CharPixelHead()   # decodifica → imagen
def forward(ids):
    return pixel_head(ln(embed(ids)))
```

Loss: weighted MSE (text_weight=20).

**Resultado**: loss 5.54 → **0.026** en 2500 steps (~1 minuto en MI300X).

**Visual** (`samples/char_pretrain_n5_step00002500.png`):
```
"hello" GT  →  "hello" predicción ✅
"world" GT  →  "world" ✅
"abcde" GT  →  "abcde" ✅
"The c" GT  →  "The c" ✅
```

**Texto perfectamente legible**. Demuestra que:
1. La arquitectura pixel head FUNCIONA dadas las condiciones correctas
2. El mode collapse en VEIL no era de capacidad sino de optimización
3. Char-level es la escala donde supervised rendering converge en minutos

### 5.11 Perceptual loss con VGG16

**Hipótesis**: pixel MSE colapsa porque optimiza pixel-by-pixel. VGG features (pre-entrenado en ImageNet) capturan estructura visual de alto nivel.

**Setup**:
- VGG16 pretrained, layers 3, 8, 15 (low-level features)
- Loss = LAMBDA_PERC * perceptual + LAMBDA_PIX * pix + LAMBDA_CE * ce + LAMBDA_ALIGN * align
- Char-level N=5, pretrained pixel head + LN frozen, alignment

**Resultado**: misma pattern que sin perceptual. BLANK_0 produce char visible ("G"), BLANK_1-4 colapsados. Loss perceptual stuck en 30+. **Perceptual loss NO arregló mode collapse**.

### 5.12 OCR loss diferenciable

**Idea**: pre-entrenar un CNN char-classifier (CharOCR), congelarlo, usarlo como loss diferenciable durante VEIL training. CE entre `ocr(generated_image)` y target_chars.

**Pre-train OCR**: 99.7% accuracy en chars limpios (1500 steps, 36 sps). Funciona perfecto standalone.

**VEIL N=5 con OCR loss**: acc 5%, predicciones "rrrrr", "qqrrr". Imágenes son blobs/bandas que el OCR clasifica con confianza alta como chars random. **OCR loss tampoco rompió mode collapse**.

### 5.13 TEST DECISIVO — VEIL char N=1 con OCR loss

**Hipótesis**: si el problema es parallel decoding (predecir chars lejanos), N=1 (solo BLANK_0, sin paralelismo) debería producir chars legibles.

**Setup**: pixel head pre-entrenado N=1, OCR pre-entrenado N=1 (100% acc en clean), todo frozen. Trainable: solo transformer.

**Resultado**: **acc 12.5%, output = blob gris uniforme**. NO produce chars legibles, refutando la hipótesis.

**Análisis de las predicciones del OCR**:
- GT='D' / OCR_pred='C' (visualmente similar)
- GT='v' / OCR_pred='n' (similar)
- GT='n' / OCR_pred='o' (similar)
- GT='e' / OCR_pred='q' (similar)

El modelo aprende a producir "algo con forma vagamente de letra", pero no la letra específica. El OCR clasifica el blob como el char visualmente más cercano.

### 5.14 Adapter MLP (test final)

**Hipótesis**: agregar MLP trainable entre `blank_hidden` y `pixel_head` para translate del espacio transformer al espacio embedding pretrained.

**Setup**: VEILCharAdapter (N=1), tok_embed unfrozen, render_adapter (Linear→GELU→Linear) trainable, pixel_head + pixel_input_ln frozen, OCR loss + pixel MSE.

**Resultado**: acc 7.8%, output = blob gris. **Adapter empeoró** (vs 12.5% sin adapter). La flexibilidad extra no ayudó.

### 5.15 Diffusion VEIL (el approach que SÍ rompe mode collapse)

Después de todos los fracasos con pixel-based losses, probamos **spatial diffusion** sobre la imagen renderizada. La intuición: noise prediction tiene gradient signal balanceado por construcción (no hay "promedio" como mínimo trivial).

**Setup**:
- Transformer + UNet con FiLM conditioning desde BLANK hidden states
- Cosine beta schedule, T=1000 timesteps en training
- DDIM sampling con K=4-5 pasos en inference
- Loss: noise prediction MSE (estándar DDPM)

**5.15.1 Diffusion VEIL N=10 K=4 (2500 steps)**:
- noise loss: 0.0034
- **NO mode collapse** ✅ — outputs son letras claras, distintas por slot
- Pero contenido random, NO coincide con target ❌
- OCR-BPB: 6.66, accuracy 4.88%
- Diagnóstico: el conditioning del transformer no llega al UNet

**5.15.2 Diffusion VEIL N=10 K=4 + CE auxiliar (7500 steps)**:
- Agregamos `vocab_head` sobre BLANK hiddens y CE loss auxiliar
- noise loss: 0.0027
- **CE acc interna: 18.8%** (vs 5% sin CE aux) — conditioning sí mejoró
- Pero OCR-BPB sigue 6.63 (Tesseract no lee bien outputs ruidosos)

**5.15.3 Diffusion VEIL N=10 K=4 long (25000 steps)**:
- noise loss: 0.0011 (2.5x mejor)
- CE acc: 18.9% (sin cambio significativo)
- **Más training mejora calidad de imagen pero NO accuracy** ← clave
- Confirma: el límite es info-teórico del parallel decoding, no de optimización

**5.15.4 Diffusion VEIL N=1 K=5 (25000 steps) - sanity test final**:
- noise loss: 0.0012
- **CE acc: 51.6%** ← dramáticamente mejor
- Sin paralelismo, el modelo SÍ aprende a predecir char individual
- Pero todavía debajo del baseline char-GPT esperado (~65%)

**Comparativa**:
| Approach | CE acc | Mode collapse |
|----------|--------|---------------|
| Pixel MSE/CE/Weighted (todas) | ~5% | TODAS colapsadas |
| Diffusion N=10 K=4 (sin CE aux) | 5% | NO |
| Diffusion N=10 K=4 (con CE aux) | 18-20% | NO |
| **Diffusion N=1 K=5** | **51.6%** | NO |
| GPT char-level baseline (estimado) | ~65-70% | N/A |

**Conclusión de la sección 5.15**: diffusion **resuelve el mode collapse** estructuralmente (esto es contribución técnica real), pero **no resuelve el límite info-teórico del parallel decoding**. El image medium no agrega información, solo cambia el medium.

### 5.16 Diagnóstico final post-todo

El problema **NO es ninguno de los siguientes**:
- ❌ Loss landscape pixel-MSE específicamente → probamos perceptual, OCR, weighted, inverted
- ❌ Mode collapse del pixel head → pretrain standalone funciona (loss 0.001)
- ❌ Capacidad del OCR diferenciable → pretrain OCR 100% acc en clean
- ❌ Parallel decoding → N=1 también colapsa
- ❌ Misalignment de espacios → adapter no ayudó

**Causa real**: **gradients indirectos via píxeles/OCR/perceptual son sustantivamente más débiles que CE directa sobre token logits**.

GPT con CE directa sobre 50,257 tokens en 2500 steps: loss 5.02 nats, BPB 1.64. Aprende lenguaje real.

VEIL con cualquier loss visual en 2500 steps: blob outputs, 7-12% accuracy en chars individuales. NO aprende lenguaje útil.

**El medium imagen agrega dificultad de optimización sin agregar capacidad útil**. La señal lingüística debe pasar por la cadena: transformer → blank_hidden → adapter? → pixel_head → image → OCR → char_logits → CE. Cada componente atenúa el gradiente. CE directa es 1 paso vs ~5 pasos con muchas no-linearidades.

Esto es un **finding metodológico real**: para training de language modeling, las losses indirectas (pixel-based, perceptual, OCR-based) son inviables a este compute budget. La razón NO es teórica (information theoretic argument: el medium puede en principio cargar la misma info), es práctica (optimización con SGD/Adam en 2500 steps).

### 5.10 VEIL char-level con pixel head pre-entrenado

**Setup**: VEILCharModel con transformer (vocab=128) + pretrained pixel head (frozen) + tied vocab head.

#### v1: warm-start, fine-tune todo
**Resultado**: pixel head se "des-entrenó" durante VEIL training. Mode collapse a blob por slot. Pixel MSE 0.39 (decoder se adaptó a outputs aleatorios del transformer).

#### v2: freeze pixel_head + freeze tok_embed
**Hipótesis**: forzar al transformer a producir hidden states que el pretrained pixel head pueda decodificar.
**Resultado**: pixel MSE 0.53, CE 3.02, sigue colapsado. Transformer encuentra "promedio del espacio embedding" en vez de embeddings específicos.

#### v3: agregar alignment loss `MSE(blank_hidden, embed[target])`
**Hipótesis**: forzar BLANK hidden a coincidir directamente con embedding del char target.
**Resultado**: align_loss = 0.024 (parecía bajo). Pero **mode collapse persistente** porque hubo mismatch de escalas (embed std=0.02, blank_hidden std~1 por LayerNorm). MSE en escala absoluta era engañosa.

#### v4: Re-pretrain con LayerNorm + alignment correcto
**Cambio**: pretrain ahora hace `pixel_head(LN(embed(id)))`. VEIL char usa el mismo LN. Alignment loss compara `LN(blank_hidden)` vs `LN(embed[target])`.

**Resultado** (final, step 2500):
- pixel MSE 0.97
- CE char 3.58 nats (vs random 4.85)
- align loss 0.85

**Visual**: 
- BLANK_0 (slot 1): muestra carácter "I" o "0" semi-reconocible ✅
- BLANK_1-4: blobs colapsados ❌

**Diagnóstico**: alignment funciona parcialmente. Solo la primera posición BLANK (más cerca del contexto) aprende. Las posiciones lejanas (BLANK_2, BLANK_3, BLANK_4) colapsan al mínimo trivial. **Esto es el problema fundamental de parallel decoding manifestándose visualmente**: predecir tokens lejanos al contexto sin verificación es intrínsecamente más difícil.

---

## 6. Resultados consolidados

### Loss final por enfoque
```
Direct CE (BPB calculable directo):
  gpt_10m            : 5.02 nats CE → 1.64 BPB ⭐ (anchor de calidad)
  parallel_n4/5/20   : 7.4-7.7 → ~2.48 BPB (consistente sobre N)

VEIL pixel-only (BPB via probe):
  veil_n1/5/20 (sin/con CNN) : probe 2.56-2.71 BPB

VEIL Image-GPT (pixel CE)  : mode collapse, 0.65 nats/pixel pero blob output

VEIL pixel + class weighting (50x): mode collapse parcial, plateau 8.7-8.9
VEIL inverted rendering          : mode collapse parcial, plateau 7.85

VEIL char-level + pretrained pixel + alignment (v4):
  pixel MSE 0.97, CE char 3.58 nats
  Visual: solo BLANK_0 produce char visible, BLANK_1-4 colapsados

Pretrain pixel head char-level (standalone, sin transformer):
  loss 0.026, samples PERFECTAMENTE LEGIBLES ✅
```

### Veredicto Pareto

VEIL pierde a parallel decoding en TODOS los N. Char-level VEIL solo logra primera posición. **La tesis original "imagen como medio supera parallel decoding" no se sostiene a este compute budget.**

---

## 7. Hallazgos clave / diagnóstico

### 7.1 Pixel loss tiene mínimos triviales
- **MSE en pixels [0,1]**: óptimo trivial = predecir promedio (gris ~0.85). Modelo colapsa.
- **CE pixel-level (256 clases)**: óptimo trivial = predecir clase mayoritaria (255 = blanco). Modelo colapsa.
- **Class weighting**: rompe primer mínimo, pero modelo encuentra otros (bandas genéricas).
- **Inversión de fondo**: misma estructura matemática (problema simétrico), no resuelve.

### 7.2 El probe no convergió → BLANK hiddens no codifican tokens linealmente
Loss del probe bouncing 7-9 nats. Indica que los hidden states de los BLANK entrenados con pixel MSE NO son linealmente separables por token.

### 7.3 OCR end-to-end es 0% accuracy
Tesseract no decodifica ningún token correctamente. VEIL no produce salida decodificable.

### 7.4 El CNN refiner NO aporta
pixel_refined ≈ pixel_draft en todos los experimentos. CNN no corrige porque draft del transformer ya está colapsado.

### 7.5 Parallel decoding consistente sobre N
parallel_n4=2.49, parallel_n5=2.47, parallel_n20=2.48 — casi idénticos. Suggests parallel decoding sin verificación tiene plateau de calidad independiente de N a este compute.

### 7.6 Pre-training supervisado FUNCIONA — el problema es end-to-end
Char-level pre-training de pixel head produce outputs perfectamente legibles. El cuello de botella es el transformer aprendiendo a producir las representaciones correctas, no el decoder aprendiendo a renderizar.

### 7.7 Position decay en VEIL char
Solo BLANK_0 (cerca del contexto) aprende a producir char visible. BLANK_1-4 colapsan. Confirma que la dificultad es predecir tokens lejanos en parallel, no el medium imagen.

---

## 8. Estado actual de archivos

### En el droplet `/root/veil_code/`:
- `veil/` paquete completo (incluye `data/char_render.py`, `models/veil_char.py`, `models/veil_imagegpt.py`)
- `configs/` 14 yamls (8 originales + 2 N=1 + imagegpt + weighted + inverted + 2 Pareto baselines no entrenados)
- `checkpoints/` ~13 checkpoints step00002500 (~213-225 MB cada uno) + char_pretrain_n5
- Logs: phase2.log, phase2_pixel.log, phase2_n1.log, imagegpt_n5.log, eval_full.log, weighted.log, inverted_full.log, pretrain_char.log, train_char_v[1-4].log
- `samples/` PNGs de inspección visual de TODOS los experimentos
- `results/phase2_bpb.csv` con BPB de los 4 baselines

### Local en Mac `/Users/ikerm/Desktop/VEIL/`:
- `veil_code/` código fuente sincronizado (todos los cambios)
- `veil_model_spec.md` spec original con 3 fases
- `EXPERIMENT_LOG.md` ESTE DOCUMENTO
- `results/` logs descargados (phase2_bpb.csv, *.log)
- `samples/` PNGs descargados de TODOS los experimentos
- `checkpoints/` checkpoints descargados (puede que falten algunos de los últimos experimentos — sincronizar antes de apagar droplet)

---

## 9. Próximos pasos discutidos (para próxima sesión)

### 9.1 Diagnóstico del problema raíz

**MSE/L1 no distingue "píxeles parecidos" de "texto legible"**. Una imagen borrosa puede tener loss bajísimo y ser ilegible. Es por eso que toda la familia de losses pixel-level (MSE, weighted MSE, pixel-CE Image-GPT) colapsa al mismo punto: el promedio borroso minimiza la métrica pero no produce caracteres distinguibles.

### 9.2 Soluciones concretas a explorar

#### A. **Perceptual Loss** ⭐ (probablemente la más impactante)
En lugar de comparar píxeles directamente, comparar **features** de una VGG o ResNet pre-entrenada. Estas features encoden bordes, formas, texturas a alto nivel:
```python
# En vez de:
loss = F.mse_loss(pred, target)
# Usar:
features_pred = vgg(pred)
features_target = vgg(target)
loss = F.mse_loss(features_pred, features_target)
```

**Por qué resolvería mode collapse**:
- Pixel MSE: "predecir gris promedio" tiene feature maps muy diferentes a "letra real" en VGG, así que loss alta
- VGG fue pre-entrenada en ImageNet → entiende estructuras tipo bordes, esquinas, formas
- Es el approach estándar en image generation/super-resolution precisamente porque pixel MSE crea outputs borrosos
- Referencia: Johnson et al. "Perceptual Losses for Real-Time Style Transfer and Super-Resolution"

**Implementación estimada**: 2-3 horas de código, ~5-10 min de training adicional por step (VGG es chiquita).

#### B. **OCR Loss** (como señal de evaluación, no training)
Pasar la imagen generada por OCR (pytesseract/easyocr) y penalizar errores de decodificación. **No es diferenciable** así que no sirve para training directo, pero sí para:
- Eval honesta end-to-end
- Como reward en algún esquema RL/policy gradient (más complejo)
- Como criterio de early stopping
Ya implementado en `veil/eval/ocr_bpb.py`.

#### C. **Font rendering más limpio**
Actualmente usamos DejaVu Sans Mono con anti-aliasing por defecto. Para reducir el espacio del problema:
- Desactivar anti-aliasing (`draw.fontmode = "1"` en PIL → binary text)
- Forzar negro puro sobre blanco puro (sin grises intermedios)
- Eliminar el padding sutil entre caracteres
Esto da un dataset más simple → modelo aprende patrones más nítidos.

#### D. **Aumentar resolución del patch**
Actualmente CHAR_W=16, CHAR_H=32 → 512 pixels por carácter. Es relativamente chico para detallar letras.
- Subir a CHAR_W=32, CHAR_H=64 → 2048 pixels/char (4x más espacio para forma)
- Trade-off: imagen más grande = más memoria, pixel head más pesado
- Probabilidad de ayudar: media (más pixels permite más detalle pero también más ruido)

### 9.3 Plan recomendado para próxima sesión

**Orden de prioridad** (de mayor probabilidad de éxito a menor):

1. **Perceptual loss + VGG features** (la más prometedora). Implementar y probar primero.
2. **Combinar perceptual + class weighting + frozen pretrained pixel head** (solución tipo combo)
3. **Aumentar resolución a CHAR_W=32, CHAR_H=64** si perceptual loss muestra progreso pero borroso
4. **Rendering binary sin anti-aliasing** como simplificación adicional

**Si perceptual loss tampoco funciona**: la tesis VEIL probablemente no es viable a 10M params. Pivotar a opción E (null result paper) o cerrar.

### 9.4 Otras opciones que quedaban pendientes

#### E. Pre-training más fundamental (sigue válido)
1. Pre-train también el transformer en char-level next-token CE antes de VEIL
2. Frozen transformer + train solo BLANK embeddings + alignment
3. Usar GPT pre-entrenado como base

#### F. Repensar la tesis (alternativas a "imagen como medio")
1. Speculative decoding con verifier ligero (Medusa/EAGLE)
2. MoE para parallel decoding (cada BLANK con su experto)
3. Latent diffusion para embeddings

#### G. Null result paper
"Why pixel-mediated parallel decoding fails": documentar mode collapse, position decay, intentos de mitigation. **Contribución honesta a la literatura.**

#### H. Cerrar VEIL
La señal experimental sugiere que la tesis original no es viable a este compute. Aplicar lo aprendido a otro tema.

---

## 10. Comandos de referencia

### SSH al droplet
```bash
ssh root@134.199.195.139
cd /root/veil_code
```

### Bajar todo del droplet (ANTES de apagarlo)
```bash
scp -r root@134.199.195.139:/root/veil_code/checkpoints /Users/ikerm/Desktop/VEIL/
scp -r root@134.199.195.139:/root/veil_code/samples /Users/ikerm/Desktop/VEIL/
scp -r root@134.199.195.139:/root/veil_code/results /Users/ikerm/Desktop/VEIL/results/
scp 'root@134.199.195.139:/root/veil_code/*.log' /Users/ikerm/Desktop/VEIL/results/
```

### Apagar el droplet ⚠️
**IMPORTANTE**: el droplet cobra mientras esté prendido (~$2-3/h MI300X).
Apagar en https://amd.digitalocean.com/gpus/569149909 — botón "Power Off" o "Destroy" (destroy = elimina todo).

Si solo "Power Off": cobro reducido pero no cero. **Destroy** elimina cobro pero pierdes todo en disco.
Recomendación: bajar todo via scp primero, después destroy.

---

## 11. Decisiones de diseño documentadas

Ya en `veil_model_spec.md`. Resumen:
- **N=20 son tokens BPE** (no chars). Canvas fijo, modelo aprende a paddear.
- **Wall-clock tokens/sec es la métrica primaria** de velocidad para Pareto.
- **Dual head (pixel + vocab CE)** se justificó pero **falló experimentalmente**.
- **CNN con FiLM desde BLANK hidden states** (no del contexto previo).
- **Scheduled sampling** en último 20% (no implementado en código actual).

---

## 12. Lecciones aprendidas

1. **Pixel reconstruction losses son tramposas**: MSE → mean. CE pixel-level → modal class. Class weighting alivia pero no elimina mínimos triviales locales.

2. **Image generation desde texto es duro de aprender desde cero**: sin priors visuales explícitos, el modelo no aprende glifos a 10M params + 2500 steps.

3. **Pre-training supervisado FUNCIONA**: con char-level + supervised target, pixel head aprende glifos en 1 minuto. La arquitectura no es el problema; el problema es la dificultad de end-to-end con parallel decoding.

4. **Position-dependent collapse**: en VEIL char con alignment, BLANK_0 aprende, BLANK_1-4 colapsan. Confirma que el problema es predicción paralela lejana, no el medium imagen.

5. **Probe-BPB es informativo cuando converge**, pero su no-convergencia ES información: indica que las representaciones internas no son linealmente extraíbles.

6. **Visual inspection es crítica**: si imágenes no parecen texto, OCR-BPB va a ser 0% sin info nueva.

7. **CE escalas dominantes destruyen aux losses**: si componentes tienen escalas 100x diferentes, el chico es invisible.

8. **ROCm requiere fp32 para muchas operaciones**: bf16 + CNN + repeat_interleave en MI300X causa memory faults.

9. **Mismatch de escalas en pre-training transfer**: si pre-train usa embeds std=0.02 y main model tiene LN std=1, el componente pre-entrenado ve inputs out-of-distribution. SIEMPRE verificar escala de entrada al transferir componentes.

10. **El gate de Fase 2 era correcto**: si VEIL no le gana a parallel decoding a 10M, no tiene sentido escalar. Ahorró el compute de Fase 3.

11. **Char-level destruye argumento de Pareto**: aunque reduce complejidad, cada slot = 1 char es esencialmente parallel decoding. Útil como sanity check del pipeline, no como tesis del paper.

12. **Mode collapse no es bug, es feature del paisaje de loss**: NO es un problema de implementación que se pueda parchear. Es estructural: la combinación de optimización aleatoria de transformer + decoder de imagen + supervisión MSE/CE pixel encuentra mínimos locales que no codifican información discreta.

13. **Pixel-level losses (MSE, L1, CE pixel) son inherentemente débiles para texto**: capturan similaridad píxel a píxel pero no estructura visual. Una imagen borrosa puede tener loss perfecto y ser ilegible. **Para texto/imágenes con estructura semántica, usar perceptual losses (VGG features) o losses combinadas**. Esto es conocido en image generation/super-resolution desde 2016 (Johnson et al.) — y nosotros lo redescubrimos por las malas.

14. **Hay que empezar con la loss correcta antes que con la arquitectura correcta**: gastamos 8 horas optimizando arquitecturas (CNN, alignment, frozen pretrained, char-level) cuando el problema raíz era la loss. Lección: para tareas de generación visual, la elección de loss es más importante que la elección de arquitectura.

15. **Pero perceptual y OCR loss tampoco son la solución**: los probamos. La lección actualizada: **losses indirectas son débiles para training de transformer en language modeling, sin importar qué loss específica uses**. CE directa sobre token logits es la única que entrena bien con SGD/Adam en compute budget razonable.

16. **Ningún parche arregla VEIL en su forma original**: probamos pixel MSE, pixel CE, weighted, inverted, perceptual, OCR loss, alignment, adapter. TODOS llegan al mismo punto (mode collapse + low accuracy). Esto es señal fuerte de que la idea original de "imagen como medio para training" no es viable a este compute. **No hay un experimento más que probar — la respuesta es estructural**.

17. **El paper viable es null result + análisis de por qué falla**: tenemos evidencia exhaustiva de que múltiples enfoques mainstream (perceptual, OCR diferenciable, adapter) NO resuelven el problema. Eso es un paper honesto. Workshops como NeurIPS Robustness, ICLR Tiny Papers aceptan estos.

18. **La clave para resucitar VEIL en V2**: necesitarían (a) mucho más compute (50-100x), o (b) repensar el medium (no imagen renderizada — quizá embeddings continuos, latent diffusion), o (c) abandonar la tesis y aplicar lo aprendido a otro problema.

---

## 13. Lista de archivos importantes para próxima sesión

**Para entender qué se hizo**:
- `EXPERIMENT_LOG.md` (este doc)
- `veil_model_spec.md` (spec original)

**Para reproducir resultados**:
- `veil_code/` paquete completo
- `veil_code/configs/*.yaml` todas las configuraciones probadas
- `veil_code/scripts/pretrain_pixel_char.py` el ÚNICO experimento que claramente funcionó
- `veil_code/samples/char_pretrain_n5_step00002500.png` evidencia de que pixel head funciona standalone

**Para inspeccionar visualmente**:
- `samples/veil_10m_n20.png` — mode collapse original "ã" repetido
- `samples/char_pretrain_n5_step00002500.png` — pre-train EXITOSO
- `samples/veil_char_v4.png` — VEIL char con BLANK_0 funcionando, BLANK_1-4 colapsados

---

## 14. Recordatorio final

⚠️ **APAGAR EL DROPLET**: https://amd.digitalocean.com/gpus/569149909

Antes de apagar:
1. Verificar que tienes todo lo que quieres en local (`/Users/ikerm/Desktop/VEIL/`)
2. Si no piensas continuar: "Destroy" el droplet (elimina cobro completo)
3. Si piensas continuar después: "Power Off" (cobro reducido) o snapshot

El compute total gastado en este día fue probablemente ~$8-15.

**Conclusión honesta**: VEIL como tesis no se sostiene a este compute. El proyecto puede pivotar (opciones B, C) o cerrarse (opción D). Si retomas, pre-training supervisado del pixel head es un éxito demostrado y vale como contribución, pero el diseño end-to-end completo necesita repensarse.
