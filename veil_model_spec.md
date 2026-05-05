# VEIL — Visual Emission Inference Language model

## Model Specification & Experimental Plan

---

## 1. Concepto core

VEIL es un modelo de lenguaje autoregresivo que en vez de predecir un token a la vez, predice un bloque de N tokens simultáneamente como una imagen renderizada de texto. Una CNN refina la imagen para corregir inconsistencias intra-bloque que el transformer causal no puede resolver por sí solo. En inference, un OCR externo convierte la imagen final de vuelta a tokens para alimentar el siguiente bloque.

El claim central: reducir el número de pasos autoregresivos por un factor de N (donde N = tokens por bloque), manteniendo calidad comparable a un baseline del mismo tamaño en parámetros.

---

## 2. Arquitectura

### 2.1 Componentes

**Transformer (causal, GPT-style)**
- Recibe contexto de tokens previos
- Al final del contexto se appendean **N posiciones BLANK** con embeddings aprendidos: `[BLANK_0, BLANK_1, ..., BLANK_{N-1}]`. Cada BLANK_i tiene su propio embedding aprendido que representa "soy el slot i del bloque a generar"
- Cada posición BLANK produce un hidden state después del forward causal
- El transformer tiene **dos heads en training** sobre los hidden states de los BLANK:
  1. **Pixel head**: cada hidden state pasa por un stack pequeño de transposed convolutions y produce un slice de imagen `(H, W)`. Los N slices se concatenan horizontalmente formando la imagen draft `(H, W*N)`. Loss: pixel-level MSE contra la imagen ground truth renderizada
  2. **Vocab head**: cada hidden state se proyecta a logits del vocabulario (50,257). Loss: cross-entropy contra el token ground truth de esa posición. N losses de CE promediadas
- **En inference solo se usa el pixel head**. El vocab head es señal de regularización lingüística durante training (ancla la semántica para que el modelo no aprenda solo "imágenes que parecen texto") y se descarta después
- Loss del transformer = α · MSE_pixels + β · CE_tokens

**CNN refiner**
- Inputs:
  1. **Píxeles de la imagen draft** generada por el pixel head del transformer
  2. **Hidden states de las N posiciones BLANK** (los mismos que produjeron la imagen), inyectados via FiLM conditioning en cada bloque del CNN. Para cada bloque: los N hidden states → proyección lineal → gamma/beta por posición → broadcast espacial al feature map. Cada slice horizontal del feature map recibe el gamma/beta de su BLANK correspondiente, preservando información posicional
- Tiene visión bidireccional sobre toda la imagen del bloque, lo que le permite corregir inconsistencias entre posiciones que el transformer causal no podía ver intra-bloque
- Output: imagen refinada de las mismas dimensiones que la imagen draft
- Loss propia: pixel-level MSE contra la imagen ground truth

**OCR externo (solo inference)**
- PaddleOCR o Tesseract
- Convierte imagen refinada a texto, que luego se retokeniza con GPT-2 BPE para alimentar el siguiente bloque
- No participa en training (excepto en la fase de scheduled sampling, ver 2.2)

### 2.2 Flujo de training

1. Tomar secuencia de texto del corpus
2. Dividir en bloques de N tokens BPE (N=20 para experimentos principales; también se entrena N=5 para comparación)
3. Renderizar cada bloque a imagen con font monoespaciada (canvas de ancho fijo, ver 5.4)
4. Para cada bloque i, el modelo recibe los tokens de bloques 0 a i-1 como contexto, appendea N posiciones BLANK al final, y debe predecir simultáneamente la imagen del bloque i (pixel head) y los N tokens del bloque i (vocab head)
5. Transformer:
   - Pixel head → MSE_pixels contra imagen ground truth
   - Vocab head → CE_tokens contra los N tokens ground truth (promedio sobre las N posiciones)
   - **loss_transformer = α · MSE_pixels + β · CE_tokens**
6. CNN refina la imagen draft → loss_cnn (MSE contra imagen ground truth)
7. Loss total = loss_transformer + loss_cnn (gradientes separados, cada componente optimiza su propio objetivo)

**Scheduled sampling para reducir exposure bias**
- Primer 80% del training: el contexto siempre son tokens ground truth
- Último 20% del training: con probabilidad creciente p_ss (de 0 a 0.5 linealmente), sustituir tokens del contexto por la salida del propio modelo pasada por OCR
- Esto cierra el train/test mismatch: en inference el contexto está formado por tokens decodificados por OCR (que tienen errores), durante training el modelo aprende a manejar esos errores
- Costo: correr OCR durante training es caro. Considerar (a) cachear salidas OCR de bloques previos, (b) usar OCR ligero solo para esta fase, o (c) modelo de ruido aprendido que simule errores típicos de OCR

### 2.3 Flujo de inference

1. Contexto inicial de tokens
2. Transformer genera imagen draft del siguiente bloque
3. CNN refina la imagen
4. OCR externo convierte imagen refinada a tokens
5. Tokens decodificados se agregan al contexto
6. Repetir hasta longitud deseada

### 2.4 Decisiones de diseño

- **Tamaño de bloque N = 20** (principal) **y N = 5** (comparación): el N=20 da el speedup máximo teórico; N=5 da un punto intermedio para evaluar si la calidad colapsa con bloques grandes
- **N posiciones BLANK con embeddings aprendidos**: cada slot se especializa en su posición del bloque. Alternativa rechazada: una sola posición que escupe toda la imagen vía un MLP grande (no aprovecha la causalidad entre slots ni permite especialización posicional)
- **Dual head pixel + vocab durante training**: la MSE en píxeles trata "a" vs "o" como casi iguales (señal lingüística débil). El vocab head con CE ancla la semántica para que los hidden states codifiquen tokens reales, no solo "imágenes parecidas". El vocab head se descarta en inference porque la tesis del paper es que la imagen es el medio de transferencia entre bloques
- **Font monoespaciada**: facilita el OCR posterior y mantiene el ancho del canvas predecible
- **Canvas de ancho fijo con padding aprendido**: el modelo aprende a dejar espacios en blanco al final si los tokens BPE del bloque no llenan el canvas (no hay alineación 1:1 token-carácter, ver 5.4)
- **FiLM conditioning desde los hidden states de los BLANK** (no del contexto previo): más barato que cross-attention completo, le da al CNN información semántica de qué texto debe estar en cada slot horizontal
- **Pixel loss + CNN loss separadas**: previene que el transformer "delegue" trabajo de generar imagen legible al CNN
- **OCR externo en lugar de aprendido**: simplifica el MVP, problema de engineering para iteraciones futuras
- **Scheduled sampling en último 20% del training**: cierra el train/test mismatch causado por errores de OCR en inference

---

## 3. Modelos para experimentos

### 3.0 Especificaciones compartidas por todos los modelos

Para que las comparaciones sean justas, **todos los modelos VEIL y todos los baselines comparten**:

- **Vocab size**: 50,257 (GPT-2 BPE)
- **Context window**: 1024 tokens
- **Tokenizer**: GPT-2 BPE
- **Position embeddings**: learned (estilo GPT-2)
- **Activación**: GELU
- **Normalización**: LayerNorm pre-norm (estilo GPT-2 / nanoGPT)
- **Block size N (solo VEIL)**: 20 tokens por bloque para experimentos principales

### 3.1 Fase de validación (modelos chicos)

**VEIL-1M**
- Transformer: 4 capas, hidden size 128, 4 heads, FFN dim 512
- CNN: 3 bloques residuales, 64 canales base
- Context window: 1024 tokens
- Total: aproximadamente 1M parámetros
- Propósito: confirmar que el training loop funciona y que el modelo puede generar imágenes legibles

**VEIL-10M**
- Transformer: 6 capas, hidden size 256, 8 heads, FFN dim 1024
- CNN: 4 bloques residuales, 128 canales base
- Context window: 1024 tokens
- Total: aproximadamente 10M parámetros
- Propósito: primera comparación seria contra baseline, validar que la arquitectura escala

### 3.2 Fase de paper (modelos finales)

**VEIL-50M**
- Transformer: 8 capas, hidden size 512, 8 heads, FFN dim 2048
- CNN: 5 bloques residuales, 192 canales base
- Context window: 1024 tokens
- Total: aproximadamente 50M parámetros
- Modelo principal del paper

**VEIL-100M**
- Transformer: 12 capas, hidden size 768, 12 heads, FFN dim 3072
- CNN: 6 bloques residuales, 256 canales base
- Context window: 1024 tokens
- Total: aproximadamente 100M parámetros
- Modelo grande del paper para mostrar escalamiento

### 3.3 Baselines necesarios

Para cada VEIL-X necesitamos también:

- **GPT-X mismo tamaño**: misma arquitectura de transformer que VEIL-X pero con head de vocabulario estándar (proyección a 50,257 logits) en lugar de head de imagen. Mismo context window de 1024
- **GPT-X/N tamaño**: para comparar calidad a velocidad equivalente, donde N es el factor de speedup. Ejemplo: VEIL-50M con bloques de 20 tokens debería compararse contra un GPT-2.5M para el argumento de Pareto. Mismo context window de 1024

Todos los baselines son nanoGPT-style estándar para garantizar reproducibilidad.

---

## 4. Pruebas para el paper

### 4.1 Pruebas de calidad

**4.1.1 BPB en validation set**
- Reportar BPB de VEIL en el validation set del corpus de training (Wikipedia, The Pile, OpenWebText o similar)
- Comparar contra baseline del mismo tamaño y baseline del tamaño "compute-equivalent"
- Métrica principal del paper

**4.1.2 Perplexity en datasets externos**
- WikiText-103
- LAMBADA
- Penn Treebank
- Confirma que el modelo no está overfitteando al corpus de entrenamiento

**4.1.3 Calidad del OCR como factor**
- Evaluar BPB con OCR perfecto (oracle, usando ground truth del bloque) vs OCR real
- Cuantifica cuánta calidad se pierde por errores de OCR
- Importante para justificar OCR externo en el MVP

### 4.2 Pruebas de velocidad

**4.2.1 Throughput (tokens/segundo) — MÉTRICA PRIMARIA DE VELOCIDAD**
- Wall-clock real medido en GPU estándar (A100, V100, o lo que sea reproducible)
- Incluye overhead de transformer + CNN + OCR (todo lo que corre por cada bloque)
- Reportar para batch size 1 (latencia) y batch sizes mayores (throughput)
- Comparar contra todos los baselines
- Esta es la métrica honesta para Pareto frontier — no se acepta otra para el claim principal del paper

**4.2.2 Latencia wall-clock por longitud de generación**
- Tiempo real para generar 100, 500, 1000 tokens
- Mismo principio que 4.2.1: incluye todos los componentes

**4.2.3 Decoding steps (métrica secundaria)**
- Número de pasos autoregresivos para generar 1024 tokens
- VEIL debería ser N veces menor que baseline
- Solo se reporta para mostrar la reducción del cuello de botella autoregresivo, no como evidencia de speedup real

**4.2.4 Profile de tiempo por componente**
- Cuánto tiempo tarda transformer vs CNN vs OCR en inference
- Útil para identificar dónde optimizar en futuro trabajo

### 4.3 Pruebas de escalamiento

**4.3.1 Curvas de scaling**
- BPB vs parámetros para VEIL-1M, 10M, 50M, 100M
- Comparar slope con baselines para ver si VEIL escala mejor, igual, o peor

**4.3.2 Efecto del tamaño de bloque N**
- Entrenar VEIL-10M con N = 5, 10, 20, 50
- Reportar BPB y throughput para cada uno
- Identificar el sweet spot del tradeoff

**4.3.3 Pareto frontier**
- Gráfica con calidad (BPB) en un eje y velocidad (tokens/sec) en el otro
- Plotear todos los modelos VEIL y todos los baselines
- El claim del paper se sostiene si VEIL está en o por encima de la frontera de los baselines

### 4.4 Ablations

**4.4.0 Experimento mínimo crítico — Imagen como medio (define si el paper tiene tesis)**

Esta es la ablation existencial del paper. Se corre en **tres fases con gating** entre cada una para no malgastar compute: si Fase 1 no muestra señal, no se gasta crédito en Fase 2; si Fase 2 falla, no se gasta en Fase 3.

**Fase 1 — Tamaño 1M en Colab T4 (gratis, ~2h, esta semana)**
- 8 configuraciones a 1M parámetros, ~10-15 min cada una en T4
- Modelos undertrained, BPB absoluto será malo, pero la **comparación relativa** entre configs es la que importa
- **Gate**: si VEIL completo (config 8) no le gana al menos a parallel decoding N=20 (config 4) en BPB relativo, parar y reformular tesis. No invertir RunPod credits

**Fase 2 — Tamaño 10M en RunPod A100 (~$15-20 en créditos, solo si Fase 1 pasa el gate)**
- Mismas 8 configuraciones a 10M parámetros, ~1-1.5h cada una en A100
- Numbers reales para someter a peer review en BPB y wall-clock
- **Gate**: si VEIL completo no domina el Pareto frontier en esta tabla, reformular tesis o pivotear a "VEIL como variante de parallel decoding con regularización pictórica"

**Fase 3 — Escalamiento a 50M-100M en RunPod A100 (~$50-100 en créditos, solo si Fase 2 confirma)**
- VEIL-50M y VEIL-100M completos + sus baselines GPT del mismo tamaño
- Confirma que el aporte de VEIL escala (no se evapora con tamaño)
- Datos finales del paper

**Tabla de las 8 configuraciones (idéntica para Fase 1 a 1M y Fase 2 a 10M)**

Mismos seeds, mismo corpus, mismos training steps, mismo hardware dentro de cada fase:

| # | Modelo | N | Heads | CNN | Imagen como medio | BPB | Tokens/sec wall-clock |
|---|--------|---|-------|-----|-------------------|-----|----------------------|
| 1 | GPT baseline | 1 | vocab | — | no | ? | ? |
| 2 | Parallel decoding puro | 4 | vocab | — | no | ? | ? |
| 3 | Parallel decoding puro | 5 | vocab | — | no | ? | ? |
| 4 | Parallel decoding puro | 20 | vocab | — | no | ? | ? |
| 5 | VEIL sin CNN | 5 | dual (pixel+vocab) | no | sí (OCR sobre imagen del transformer) | ? | ? |
| 6 | VEIL completo | 5 | dual (pixel+vocab) | sí | sí | ? | ? |
| 7 | VEIL sin CNN | 20 | dual (pixel+vocab) | no | sí (OCR sobre imagen del transformer) | ? | ? |
| 8 | VEIL completo | 20 | dual (pixel+vocab) | sí | sí | ? | ? |

**Notas críticas sobre el protocolo**:
- Los modelos parallel decoding (2, 3, 4) se entrenan **puros, con vocab head únicamente**. NO se reciclan los vocab heads de los VEIL completos — esos fueron regularizados por el pixel head durante training y no son baselines limpias
- Reportar BPB y tokens/sec wall-clock para los ocho. El Pareto frontier se grafica con esas dos columnas
- N=4 para parallel decoding porque es el rango natural donde funciona (Medusa, EAGLE). Sirve como referencia favorable para parallel decoding y ancla de "hasta dónde llega parallel decoding cuando le das condiciones favorables"
- N=5 y N=20 son los puntos de comparación directa donde VEIL y parallel decoding se evalúan a igualdad de N

**Lectura de resultados**:
- Si VEIL completo (8) ≤ parallel decoding (4) en Pareto: la imagen no aporta, el paper se reformula
- Si VEIL completo (8) > parallel decoding (4) y VEIL sin CNN (7) ≈ parallel decoding (4): el aporte real es el CNN, la imagen es solo el sustrato que lo habilita
- Si VEIL sin CNN (7) > parallel decoding (4): la imagen como medio aporta por sí sola (inductive bias espacial / representación continua compartida del bloque)
- Comparar (5,6) vs (7,8) muestra cómo cambia el aporte de la imagen y del CNN al variar N

**4.4.1 Sin CNN refiner (incluido en 4.4.0 como configs 5 y 7)**
- Cuantifica cuánto aporta el CNN al resultado final, aislado de la imagen como medio

**4.4.2 Sin FiLM conditioning**
- CNN recibe solo la imagen draft, sin info de hidden states de los BLANK
- Mide cuánto importa el conditioning semántico vs solo refinamiento visual

**4.4.3 Sin vocab head durante training (solo pixel head)**
- Entrenar el transformer únicamente con MSE en píxeles, sin la señal de CE
- Valida la decisión de dual head: ¿el modelo aprende lenguaje real solo con MSE en píxeles, o necesita el ancla semántica del vocab head?

**4.4.4 Sin scheduled sampling**
- Entrenar 100% con ground truth, sin la fase de scheduled sampling
- Mide el impacto del exposure bias en la calidad de inference

**4.4.5 Variantes de α y β (peso pixel vs vocab loss)**
- Probar (α=1, β=0.1), (α=1, β=1), (α=1, β=10), (α=0, β=1)
- α=0, β=1 es el caso "vocab head domina, pixel head es secundario" → útil para entender el límite

**4.4.6 Loss única vs dual loss para CNN**
- Comparar entrenar con solo la loss del CNN vs ambas losses (transformer y CNN) por separado
- Valida la decisión de diseño de gradientes separados

**4.4.7 Tamaño relativo CNN/transformer**
- Variar la proporción de parámetros entre los dos componentes
- Encontrar el balance óptimo

### 4.5 Pruebas cualitativas

**4.5.1 Inspección visual de outputs**
- Mostrar imágenes draft del transformer vs imágenes refinadas por el CNN vs ground truth
- Útil para entender qué tipos de errores corrige el CNN

**4.5.2 Análisis de errores de OCR**
- Categorizar tipos de errores: caracteres confundidos, palabras malformadas, espaciado incorrecto
- Sugiere direcciones de mejora futura

**4.5.3 Generación de texto largo**
- Generar 1000+ tokens y evaluar coherencia, repetición, calidad gramatical
- Comparar muestras lado a lado contra baselines

### 4.6 Pruebas de robustez

**4.6.1 Sensibilidad al font**
- Entrenar y evaluar con fonts ligeramente diferentes
- Confirma que el modelo no está aprendiendo idiosincrasias del font específico

**4.6.2 Sensibilidad a la resolución de imagen**
- Probar diferentes resoluciones de imagen output
- Tradeoff entre tamaño del modelo y calidad del OCR

**4.6.3 Comportamiento out-of-distribution**
- Texto en otros idiomas, código, símbolos especiales
- Mide si el modelo generaliza más allá del corpus de entrenamiento

---

## 5. Dataset y tokenización

### 5.1 Corpus de training
- **FineWeb** (HuggingFaceFW/fineweb)
- Subset sugerido: **fineweb-10BT** (10 billones de tokens) o **fineweb-100BT** según recursos disponibles
- Para validación inicial con VEIL-1M y VEIL-10M basta con un sample de 1B-3B tokens
- FineWeb es preferible sobre The Pile/OpenWebText por mejor calidad de filtrado, deduplicación y ser el estándar actual en papers nuevos

### 5.2 Tokenización
- **Tokenizer**: GPT-2 BPE (50,257 tokens) — estándar de facto, compatible con baselines
- **Vocab size**: 50,257
- **Context window**: 1024 tokens para baseline y para VEIL
- Para VEIL con N=20, esto significa que el contexto de 1024 tokens equivale a ~51 bloques previos visibles

### 5.3 Pre-procesamiento
- Tokenizar todo el corpus con GPT-2 BPE
- Dividir en secuencias de 1024 tokens
- Para training de VEIL: cada secuencia se divide internamente en 1024/N bloques de N tokens cada uno
- Renderizar cada bloque a imagen con el pipeline descrito abajo

### 5.4 Renderizado de imágenes
- Font monoespaciada: **DejaVu Sans Mono** (open source, disponible cross-platform)
- Tamaño de carácter: 16x32 píxeles (ancho x alto)
- **Canvas de ancho fijo, sin alineación token-carácter**: como el tokenizer es BPE, un token puede ser 1-N caracteres. Se decodifican los N tokens del bloque a texto y se renderiza el texto completo en una imagen de ancho fijo
- Imagen de bloque para N=20: **480x32 píxeles** (capacidad ~30 caracteres, suficiente para el promedio de 1.3 chars/token en inglés con margen)
- Imagen de bloque para N=5: **128x32 píxeles** (capacidad ~8 caracteres, mismo principio)
- Padding: el modelo aprende a dejar fondo blanco al final si los tokens BPE del bloque no llenan el canvas
- Truncación: en el caso raro donde los tokens decodificados excedan la capacidad del canvas, se trunca a nivel de carácter al final. La pérdida solo se computa sobre los tokens que efectivamente caben en el canvas (importante para que los gradientes sean coherentes con la información disponible)
- Antialiasing activado
- Color: texto negro sobre fondo blanco (mejor para OCR que el inverso)

### 5.5 Validation set
- Split estándar de FineWeb si está disponible, o separar el último 1% del corpus tokenizado
- Mismo pipeline de renderizado que training
- Aproximadamente 10M-100M tokens de validation

---

## 6. Hyperparámetros sugeridos

**Optimización**
- Optimizer: AdamW (β1=0.9, β2=0.95)
- Learning rate: 3e-4 con warmup linear de 1000 steps y decay coseno hasta 3e-5
- Batch size: lo más grande que entre en GPU, gradient accumulation si es necesario
- Training steps: 50K-200K dependiendo del tamaño del modelo
- Weight decay: 0.1
- Gradient clipping: 1.0

**Pesos de loss del transformer (dual head)**
- α (peso del MSE en píxeles): 1.0
- β (peso del CE en vocab): 1.0 como punto de partida
- Variantes a probar en ablation 4.4.5: (1, 0.1), (1, 1), (1, 10), (0, 1)
- En modelos finales, ajustar β tras los primeros 5K steps si una loss domina por escala

**Scheduled sampling**
- Activar a partir del step correspondiente al 80% del training
- Probabilidad p_ss de sustituir token de contexto por OCR-decoded: rampa linear de 0 a 0.5 sobre el último 20% de steps
- OCR usado durante training: PaddleOCR ligero, batch sobre todo el contexto
- Considerar caché de OCR de bloques previos para amortizar costo

**OCR (inference y scheduled sampling)**
- Engine: PaddleOCR (preferido por velocidad batched en GPU) o Tesseract como fallback
- Idioma: inglés
- Postprocesamiento: retokenizar el texto decodificado con GPT-2 BPE antes de alimentar al siguiente bloque
- Si el OCR retorna más o menos tokens que N: truncar a N o paddear con `<|endoftext|>` para mantener tamaño fijo del bloque consumido

---

## 7. Estructura sugerida del paper

1. **Abstract**: VEIL reduce decoding steps por 20x manteniendo calidad comparable
2. **Introduction**: el problema de la latencia autoregresiva, motivación
3. **Related work**: speculative decoding, parallel decoding, image generation
4. **Method**: arquitectura, training, inference
5. **Experiments**: todos los resultados de la sección 4
6. **Analysis**: ablations, Pareto frontier
7. **Limitations**: dependencia de OCR externo, costo del CNN, escalabilidad
8. **Conclusion**: contribuciones, trabajo futuro

---

## 8. Riesgos y mitigaciones

- **OCR como cuello de botella**: si los errores de OCR degradan calidad significativamente, considerar OCR aprendido en V2
- **CNN consume mucho compute**: si elimina la ganancia de velocidad, simplificar o eliminar
- **Coherencia intra-bloque insuficiente**: si el transformer no aprende a generar bloques coherentes, reducir N o agregar mecanismo de atención bidireccional ligera
- **Renderizado introduce artifacts**: si los bordes de caracteres confunden al modelo, ajustar antialiasing y resolución

---

## 9. Próximos pasos inmediatos

**Setup (sin compute)**
1. Implementar paquete `veil/` con todos los módulos (data, models, training, inference, eval)
2. Implementar pipeline de renderizado texto → imagen (canvas fijo, font DejaVu Sans Mono, padding aprendido)
3. Validar pipeline visualmente con notebook de demo

**Fase 1 — 1M en Colab T4 (gratis, ~2h de cómputo)**
4. Las 8 configuraciones de la tabla 4.4.0 a tamaño 1M parámetros, ~10-15 min cada una
5. Producir tabla BPB y wall-clock-T4 para las 8
6. **Decisión gate**: ¿VEIL completo (config 8) le gana al menos a parallel decoding N=20 (config 4) en BPB relativo?
   - Sí → continuar a Fase 2
   - No → parar, reformular tesis, no quemar créditos de RunPod

**Fase 2 — 10M en RunPod A100 (~$15-20 en créditos, condicional)**
7. Las mismas 8 configuraciones a 10M en A100, mismos seeds y training steps relativos al tamaño
8. Producir tabla BPB y wall-clock-A100 — números reales para el paper
9. **Decisión gate**: ¿VEIL completo domina el Pareto frontier?
   - Sí → continuar a Fase 3
   - No → reformular o pivotear historia (regularización pictórica de parallel decoding)

**Fase 3 — 50M y 100M en RunPod A100 (~$50-100 en créditos, condicional)**
10. VEIL-50M completo + GPT-50M baseline
11. VEIL-100M completo + GPT-100M baseline
12. Confirmar que el aporte escala
13. En paralelo: scheduled sampling con OCR en training loop, ablations restantes de 4.4

**Cómputo total estimado**
- Fase 1: ~2h Colab T4 gratis
- Fase 2: ~$15-20 RunPod A100
- Fase 3: ~$50-100 RunPod A100
- Total créditos pagados: ~$65-120 si todo pasa los gates
