# g06 – CafeSano-IA: diagnóstico de enfermedades en hojas de café con un VLM ajustado (QLoRA) y asistente RAG

| | |
|---|---|
| **Grupo** | g06 |
| **Integrantes** | Walter Saucedo Vega (`wsaucedov`) |
| **Cliente** | Cooperativa Agraria Cafetalera "Alto Mayo Verde" (ficticia), Moyobamba, San Martín. Usuario: técnico extensionista |
| **Modalidad** | multimodal (imagen + texto: VLM ajustado y capa LLM con RAG) |
| **Estado** | CP1 ☑ · CP2 ☑ · Artículo ☑ · CP3 ☑ · CP4 ☐ · Final ☐ |

> **Nota de versión.** Por sugerencia del profesor, se reemplazó el detector YOLO de la versión inicial del CP1 por un **modelo de visión y lenguaje (VLM) ajustado con QLoRA**, y el artículo base pasó a ser Li et al. (2026). El cambio fue validado por el profesor. Ver «Cambios respecto al CP1» al final y `docs/decisions.md`.

---

## 1. Problema y cliente (CP1)

**Problema.** La **roya amarilla del cafeto** (*Hemileia vastatrix*) es la enfermedad del café que más daño causa en el Perú. Según el SENASA, en una campaña reciente su incidencia estuvo entre 32 % y 70 % (RIVAR, 2025). El café peruano lo producen sobre todo pequeños productores: más de 220 000 en quince regiones. El **ojo de gallo** (*Mycena citricolor*) también es frecuente en las zonas húmedas de San Martín. Hoy el diagnóstico es **visual y manual**: depende de la experiencia del técnico, suele llegar tarde, cuando la severidad ya es alta, y no deja un registro trazable. Además, la recomendación de manejo no siempre sigue los manuales oficiales del INIA y del SENASA.

**Cliente.** Es una cooperativa ficticia del Alto Mayo (San Martín), con unos 300 socios y 4 técnicos de campo.
- **Usuario principal:** el técnico extensionista, que fotografía hojas en la finca y debe emitir un diagnóstico y una recomendación.
- **Usuario secundario:** el productor, que recibe el informe en lenguaje sencillo.

**Proceso actual.** El técnico revisa la parcela a simple vista, estima la severidad según su experiencia y recomienda un tratamiento de memoria o con un manual impreso.

**Evidencia inicial.** *[Pendiente: entrevista breve a un técnico o productor cafetalero: cómo detecta hoy la roya, cuánto tarda y qué consulta para recomendar. Indicar fecha y rol, sin datos personales.]*

**Por qué importa.** Un diagnóstico más temprano y uniforme ayuda a reducir las pérdidas. Si el informe se basa en los manuales oficiales, la recomendación es trazable. La decisión final siempre la toma el técnico.

**Solución propuesta.** Foto de la hoja → **VLM ajustado con QLoRA** (Qwen2.5-VL-3B): diagnóstico (sana, roya u ojo de gallo) y síntomas visibles → **RAG** sobre los manuales del INIA y el SENASA → informe técnico en español con las fuentes citadas, en una app de Gradio.

**Métricas de éxito**
- **Diagnóstico:** exactitud, F1 macro, F1 por clase y matriz de confusión, sobre una partición de prueba sin fuga, comparados con la línea base zero-shot.
- **Generalización:** exactitud y sensibilidad para «roya» frente a «sana» en un **dataset externo** que no se usa en el entrenamiento (BRACOL).
- **RAG:** fidelidad y relevancia de las respuestas (RAGAS o rúbrica manual), sobre unas 30 preguntas.
- **Uso:** una prueba de tarea con al menos un técnico o productor.

### PEAS

| Componente | Descripción |
|---|---|
| **Desempeño (P)** | Exactitud y F1 por clase del diagnóstico; desempeño en el dataset externo; fidelidad y relevancia del informe RAG; latencia por consulta |
| **Entorno (E)** | Fincas de café arábica de San Martín; fotos de hojas tomadas con celular, con luz y fondo variables; manuales técnicos oficiales |
| **Actuadores (A)** | Diagnóstico (clase), descripción de los síntomas e informe técnico con recomendación de manejo y fuentes citadas |
| **Sensores (S)** | Cámara del celular (foto de la hoja); consulta textual del técnico; corpus recuperado de los manuales |

**Alcance.** Sí se implementa: ajuste fino con QLoRA del VLM, línea base zero-shot, prueba externa, RAG y app en Gradio. No se implementa: app móvil nativa, uso sin conexión, localización de lesiones, broca del fruto ni recomendaciones de dosis de agroquímicos sin revisión de un técnico.

---

## 2. Artículo científico base (CP1, validado por el profesor)

**Referencia.** Li, X., Bian, W., Yang, B., Li, Y., Wang, S., Qin, N., Ye, S., Bao, Z. y Sun, H. (2026). *Soybean Leaf Disease Recognition Methods Based on Hyperparameter Transfer and Progressive Fine-Tuning of Large Models*. **Agronomy**, 16(2), 218. https://doi.org/10.3390/agronomy16020218

**Idea central.** Los autores ajustan el VLM **Qwen2.5-VL-3B** con **LoRA**, congelando de forma selectiva las capas superficiales, para clasificar enfermedades en hojas de soya. Trabajan con 4 clases: sana, roya, mildiú velloso y tizón por cercospora, con el dataset ASDID (1 952 imágenes de entrenamiento y 611 de prueba). Toman los hiperparámetros de un ViT auxiliar optimizado con Optuna y aplican un ajuste fino **progresivo** en cuatro etapas. El modelo sin ajustar alcanzó en promedio **71,7 %** de exactitud; con el ajuste fino progresivo llegó a **93,8 %**. Entrenaron en una GPU de **16 GB**.

**Qué se reproduce o adapta**
- **Se reproduce:** el esquema de **línea base zero-shot frente a ajuste fino con LoRA** sobre Qwen2.5-VL-3B; la formulación del diagnóstico como respuesta del VLM a un prompt con las clases posibles; las métricas de clasificación.
- **Se adapta:**
  1. El **cultivo y la región**: hojas de café de San Martín, con roya y ojo de gallo.
  2. Se usa **QLoRA** (modelo cuantizado a 4 bits) para entrenar en una GPU T4.
  3. Se agrega una **prueba externa** con otro dataset de hojas de café (los autores reconocen que sus imágenes eran sobre todo de condiciones controladas).
  4. Se agrega una **capa RAG**, que el artículo no tiene.

**Trabajo relacionado.** Zhang y Feng (2026), *Plants*, https://doi.org/10.3390/plants15131932 (Qwen2.5-VL de 7B con LoRA). Fragoso et al. (2025), *Applied Sciences*, 15(9), 5040, https://doi.org/10.3390/app15095040 (detección con YOLO en café; artículo base de la versión inicial). Mondal, S., arXiv:2505.21544 (YOLOv8 con RAG para café; preprint sin evaluación cuantitativa del RAG).

### Modelo preentrenado

| Campo | Detalle |
|---|---|
| **Modelo y versión** | `Qwen/Qwen2.5-VL-3B-Instruct` (Qwen2.5-VL, versión instruct de 3 B) |
| **Pesos** | https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct |
| **Licencia** | Qwen Research License: uso de investigación y académico; el uso comercial requiere permiso de Alibaba Cloud |
| **Tarea original** | Modelo de visión y lenguaje (imagen + texto → texto), ajustado con instrucciones |
| **Parámetros** | ~4 B en total (LLM de 3 B + codificador visual) |
| **Relación con el artículo base** | Es el mismo modelo que Li et al. (2026) ajustan con LoRA. Se reproduce la comparación zero-shot frente a ajuste fino; se adapta al café de San Martín y se usa QLoRA en 4 bits |
| **Cómputo previsto** | Google Colab, GPU T4 de 16 GB. Medido: 3,5 GB pico en 4 bits y 7,1 GB en float16 (inferencia); evaluación por lotes en float16: 8,1 GB pico. QLoRA estimado: 8–12 GB |
| **Plan B** | `Qwen/Qwen3-VL-2B-Instruct` (Apache-2.0, ~2 B), misma familia y mismo flujo de ajuste |
| **Evidencia** | `notebooks/00_prueba_modelos_candidatos.ipynb` (T4): 2/3 aciertos zero-shot con 3,5 GB de VRAM pico en 4 bits; plan B: 1/3 con 2,3 GB |

**LLM de la capa RAG:** `Qwen2.5-7B-Instruct` (Apache-2.0), cuantizado a 4 bits con Ollama; alternativa: Llama 3.1 8B por el nivel gratuito de Groq.

---

## 3. Datos (CP2)

| Dataset | Uso | Fuente / licencia | Volumen | Etiquetas |
|---|---|---|---|---|
| **Hojas de café de Saposoa** (San Martín) | Entrenamiento, validación y prueba | [Mendeley, DOI 10.17632/mfpxg4y65r.2](https://doi.org/10.17632/mfpxg4y65r.2) · CC BY 4.0 | 1 499 recibidas → 1 498 útiles | sana, roya y ojo de gallo |
| **BRACOL revisado** (Brasil, formato YOLO) | Solo prueba externa | Mendeley Data / Roboflow · licencia por confirmar | 200 muestreadas (100 sanas, 100 con roya) de 1 744 | sana y roya (derivadas de las cajas) |
| Corpus RAG | Recuperación (no entrena) | Manuales del INIA y el SENASA (públicos) | — | — |

Los datasets completos no se versionan; ver `data/README.md`.

**Limpieza.** Se verificó que cada archivo se pudiera abrir y se calcularon huellas MD5 (duplicados exactos) y hashes perceptuales de 64 bits (fotos casi idénticas). Como todas las fotos son una hoja centrada sobre fondo blanco, el hash da distancias bajas incluso entre hojas distintas; por eso el umbral se calibró con un control negativo: las clases se fotografiaron en días distintos, así que ningún par entre clases puede ser la misma foto. Se eligió el umbral más alto sin pares entre clases (≤ 1 bit).

| Clase | Inicial | Eliminadas | Final |
|---|---|---|---|
| sana | 499 | 0 | 499 |
| roya | 500 | 1 (archivo dañado) | 499 |
| ojo de gallo | 500 | 0 | 500 |
| **total** | **1 499** | **1** | **1 498** |

Duplicados exactos: 0. Fotos casi idénticas confirmadas: 0 (el hash no distingue bien en este dataset; se declara como limitación).

**Particiones.** Estratificadas por clase y agrupadas por fotos casi idénticas (`StratifiedGroupKFold`, semilla 42); una verificación automática comprueba que ningún grupo cruce particiones. Listado en `data/splits/saposoa_particiones.csv`.

| Clase | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---|---|
| sana | 357 | 71 | 71 | 499 |
| roya | 355 | 72 | 72 | 499 |
| ojo de gallo | 358 | 71 | 71 | 500 |
| **total** | **1 070** | **214** | **214** | **1 498** |

**Formato para el VLM.** Cada imagen es un ejemplo de conversación: un prompt con las tres clases posibles y la respuesta `Diagnóstico: <clase>` / `Síntomas: <frase>`. La evaluación principal es sobre la clase predicha.

**Hallazgos y riesgos**
- **Sesiones de captura disjuntas por clase:** misma cámara (Samsung Galaxy A54), pero ningún día compartido entre clases. Ojo de gallo: un solo día (29/11/2025); roya: 7 días entre febrero y marzo de 2025; sana: 3 días (13/03, 15/03 y 10/05/2025). Un modelo ajustado podría aprender la sesión (luz, fondo) en lugar de la enfermedad, así que la exactitud interna puede estar inflada. Por eso la prueba externa es obligatoria. No se pudo particionar por día porque el ojo de gallo tiene uno solo.
- **Resolución:** todas las fotos miden 3056 × 3056, salvo 23 de roya de 6112 × 6112 (se reducen a 768 px antes del modelo).
- **Condiciones de laboratorio:** hojas sueltas sobre fondo blanco; en campo habrá follaje, sombras y fondos variados.
- **Prueba externa incompleta:** BRACOL no tiene ojo de gallo; ahí solo se evalúa sana frente a roya.

## 4. Línea base (CP2)

**Modelo:** `Qwen/Qwen2.5-VL-3B-Instruct` sin ajuste (zero-shot), float16, GPU T4 de Colab, lotes de 8. Prompt con las tres clases (el mismo de la Sesión 2); la clase se extrae de la línea `Diagnóstico:`. Se evalúa sobre **toda** la partición de prueba, que no se usará para ajustar nada. Intervalos de confianza al 95 % por bootstrap (1 000 remuestreos). Tiempo: 4 min 50 s para 214 imágenes; VRAM pico: 8,1 GB.

| Conjunto | n | Exactitud [IC 95 %] | F1 macro [IC 95 %] | F1 sana | F1 roya | F1 ojo de gallo |
|---|---|---|---|---|---|---|
| Prueba Saposoa | 214 | 64,0 % [57,9 %–71,0 %] | 60,8 % [55,6 %–66,9 %] | 95,9 % | 26,9 % | 59,6 % |
| BRACOL externo (sana y roya) | 200 | 52,0 % [45,0 %–59,0 %] | 61,8 % | 91,9 % | 31,7 % | — |

**Matriz de confusión (prueba Saposoa; filas = clase real, columnas = predicción)**

| | sana | roya | ojo de gallo |
|---|---|---|---|
| **sana** | 70 | 0 | 1 |
| **roya** | 5 | 14 | 53 |
| **ojo de gallo** | 0 | 18 | 53 |

**Lectura.** El modelo sin ajuste separa bien las hojas sanas de las enfermas (recall de sana: 98,6 % en Saposoa y 85,0 % en BRACOL), pero no distingue la enfermedad: respondió «ojo de gallo» en la mitad de las hojas (107 de 214) y detectó la roya solo en el 19,4 % de los casos en Saposoa y en el 19,0 % en BRACOL. Es decir, pasaría por alto cuatro de cada cinco hojas con la enfermedad más dañina. Todas las respuestas respetaron el formato pedido (0 no reconocidas).

*Referencia del artículo base (soya, otro cultivo; no comparable directamente):* 71,7 % zero-shot → 93,8 % con ajuste fino progresivo.

## 5. Mejora sobre la línea base (CP3)

**Mejora acordada:** ajuste fino con **QLoRA** del mismo modelo de la línea base (`Qwen2.5-VL-3B-Instruct`) con las 1 070 hojas de entrenamiento de Saposoa. El punto de control se elige con la partición de validación (mayor F1 macro) y se compara con la línea base con **el mismo prompt, la misma partición de prueba (214) y las mismas 200 hojas de BRACOL**. Código: `src/project/finetune.py`; ejecución: `notebooks/02_cp3_qlora_finetuning.ipynb`.

**Configuración** (siguiendo a Li et al., 2026, donde fue posible):

| Parámetro | Valor | Origen |
|---|---|---|
| Modelo base | Qwen2.5-VL-3B-Instruct en 4 bits (NF4, cuantización doble); codificador visual en float16 y congelado | QLoRA para caber en la T4 |
| LoRA | r = 8, α = 16, dropout 0,05; atención (q, k, v, o) y MLP del modelo de lenguaje | r = 8 como el artículo |
| Capas sin adaptador | Las 2 primeras del modelo de lenguaje | Congelamiento selectivo del artículo |
| Optimización | AdamW paginado de 8 bits, tasa 2e-4, calendario coseno, 3 % de calentamiento, 3 épocas, lote efectivo 8 | AdamW y coseno como el artículo |
| Respuesta objetivo | `Diagnóstico: <clase>` + una frase típica de síntomas de esa clase | El dataset solo trae la clase |
| Imágenes | 768 px de lado mayor | Igual que la línea base |
| Evaluación | Adaptador fusionado con el modelo en float16, decodificación voraz | Igual que la línea base |

**Control de fondo.** Como cada clase de Saposoa se fotografió en días distintos, una regresión logística intenta adivinar la clase **solo con el color de las 4 esquinas** de la foto. Si acierta mucho más que el azar (33 %), el fondo delata la clase y la evidencia principal es BRACOL.

**Resultados** (punto de control elegido: `checkpoint-335`, época 2,5; F1 macro en validación 98,6 %)

| Modelo | Conjunto | n | Exactitud [IC 95 %] | F1 macro [IC 95 %] | F1 sana | F1 roya | F1 ojo de gallo | Recall roya |
|---|---|---|---|---|---|---|---|---|
| Línea base (zero-shot) | Prueba Saposoa | 214 | 64,0 % [57,9 %–71,0 %] | 60,8 % [55,6 %–66,9 %] | 95,9 % | 26,9 % | 59,6 % | 19,4 % |
| QLoRA r = 8 | Prueba Saposoa | 214 | 99,1 % [97,7 %–100,0 %] | 99,1 % [97,7 %–100,0 %] | 99,3 % | 98,6 % | 99,3 % | 97,2 % |
| Línea base (zero-shot) | BRACOL externo | 200 | 52,0 % [45,0 %–59,0 %] | 61,8 % [55,6 %–67,5 %] | 91,9 % | 31,7 % | — | 19,0 % |
| QLoRA r = 8 | BRACOL externo | 200 | 96,0 % [93,0 %–98,5 %] | 97,2 % [95,0 %–99,0 %] | 98,5 % | 96,0 % | — | 95,0 % |

| Diferencia (QLoRA − línea base) | Exactitud | F1 macro | Recall roya | Comparación imagen por imagen (McNemar exacto) |
|---|---|---|---|---|
| Prueba Saposoa (n = 214) | +35,1 puntos | +38,3 puntos | +77,8 puntos | 75 hojas pasan a acertar y 0 pasan a fallar; p ≈ 5,3 × 10⁻²³ |
| BRACOL externo (n = 200) | +44,0 puntos | +35,4 puntos | +76,0 puntos | 90 pasan a acertar y 2 pasan a fallar; p ≈ 1,7 × 10⁻²⁴ |

**Control de fondo.** Una regresión logística que solo ve el color de las 4 esquinas de la foto acierta el **92,1 %** en la prueba de Saposoa (azar: 33,3 %). El atajo por sesión de captura existe: en Saposoa el fondo casi delata la clase. Por eso la evidencia principal es **BRACOL** (otra cámara, otro fondo, otro país), donde el modelo ajustado mantiene un 96,0 % de exactitud y un 95,0 % de recall para la roya. La mejora no depende del fondo de Saposoa.

**Prueba de fondo neutro (E04).** Para descartar el atajo, las mismas 214 hojas de prueba se segmentaron y se compusieron sobre un gris claro neutro (#E3E3E3), idéntico para las tres clases (fotos originales sin modificar; código en `src/project/background.py` y `notebooks/03_cp3_prueba_fondo_neutro.ipynb`).

| Modelo | Fondo | n | Exactitud [IC 95 %] | F1 macro | Recall sana | Recall roya | Recall ojo de gallo |
|---|---|---|---|---|---|---|---|
| Línea base (zero-shot) | Original | 214 | 64,0 % [57,9 %–71,0 %] | 60,8 % | 98,6 % | 19,4 % | 74,7 % |
| Línea base (zero-shot) | Neutro #E3E3E3 | 214 | 59,4 % [53,3 %–65,9 %] | 59,2 % | 98,6 % | 31,9 % | 47,9 % |
| QLoRA r = 8 | Original | 214 | 99,1 % [97,7 %–100,0 %] | 99,1 % | 100,0 % | 97,2 % | 100,0 % |
| QLoRA r = 8 | Neutro #E3E3E3 | 214 | 98,6 % [96,7 %–100,0 %] | 98,6 % | 100,0 % | 95,8 % | 100,0 % |

Con el fondo neutralizado, el modelo ajustado cambia en una sola hoja (McNemar, misma hoja con fondo original y neutro: 1 frente a 0; p = 1,0) y mantiene el 100 % de recall en ojo de gallo. La línea base, en cambio, sí se altera con el cambio de fondo (−4,6 puntos y otro reparto entre roya y ojo de gallo). El modelo ajustado no usa el fondo para diagnosticar: mira la hoja.

**Entrenamiento:** 402 pasos (3 épocas) en 164 min en una T4; VRAM pico 4,3 GB; pérdida final media 0,07. La pérdida baja casi al mínimo hacia la época 0,5; en validación, el F1 macro pasa de 86,2 % (época 0,5) a 96,7 % (época 1) y llega a 98,6 % (época 2,5).

**Análisis de errores**

| | Hoja | Línea base | QLoRA | Posible causa |
|---|---|---|---|---|
| Corregido | Hojas con roya (52 casos en prueba) | ojo de gallo | roya | El ajuste aprendió a distinguir las manchas anaranjadas de la roya de las manchas pardas y circulares del ojo de gallo, la confusión principal de la línea base (53 de 72 hojas con roya) |
| Corregido | Hojas con roya en BRACOL (19 → 95 bien detectadas de 100) | ojo de gallo o sana | roya | La mejora se mantiene con fotos de otro origen y otro fondo |
| Persistente | Roya en etapa muy temprana, con un agujero por daño mecánico y 1–2 lesiones diminutas | ojo de gallo | sana | Casi no hay síntomas visibles a 768 px |
| Persistente | Roya con pocas manchas pequeñas, redondas y aisladas | sana | ojo de gallo | Las lesiones iniciales de roya vistas por el haz se parecen a las de ojo de gallo |
| Persistente | BRACOL: 5 hojas con roya | — | ojo de gallo | Misma confusión residual entre manchas foliares |
| Persistente | BRACOL: 3 hojas sanas | — | roya | Manchas, reflejos o daños que no son enfermedad |

**Comparación con el artículo base.** Li et al. (2026) pasan de 71,7 % sin ajuste a 93,8 % con ajuste progresivo en soya (4 clases). Aquí se pasa de 64,0 % a 99,1 % en café (3 clases). Las cifras no son comparables directamente: otro cultivo, menos clases, otro dataset y, en Saposoa, un fondo que facilita la tarea. Además, la prueba externa con BRACOL (96,0 %) está descrita imagen por imagen, mientras que el artículo no desglosa sus 400 imágenes externas por origen ni por clase.

**Pesos del adaptador:** [Google Drive, carpeta `adaptador_final`](https://drive.google.com/drive/folders/1e9epj5ExEJdICZ9nUIeYtS-rYllRm52e?usp=sharing) (no se suben al repositorio). Uso: cargar `Qwen/Qwen2.5-VL-3B-Instruct` y aplicar `PeftModel.from_pretrained(modelo, "adaptador_final")`.

**Limitaciones de la mejora**
- La frase de síntomas que aprende el modelo es una descripción típica de cada clase, no una descripción de cada foto: tras el ajuste solo se evalúa la clase.
- El adaptador se entrena sobre el modelo en 4 bits y se evalúa fusionado en float16; puede haber una diferencia pequeña por la cuantización.
- BRACOL no tiene ojo de gallo: esa clase se validó en Saposoa con el fondo original y con el fondo neutralizado (100 % de recall en ambos), pero falta una prueba con fotos de otra región o tomadas en campo. Siguiente paso: colecta propia en San Martín con las tres clases fotografiadas en la misma sesión y etiquetas confirmadas por un especialista.
- La partición de prueba tiene 214 hojas: con tan pocos errores (2), el intervalo de confianza llega al 100 % y conviene no sobrerrepresentar la diferencia entre 98 % y 99 %.

## 6. Aplicación con LLM/VLM: RAG y/o agentes (CP4)

```
usuario (foto) → app/ (Gradio) → VLM ajustado (Qwen2.5-VL-3B + QLoRA) → diagnóstico y síntomas
               → recuperador RAG (multilingual-e5-small + FAISS, manuales INIA/SENASA)
               → LLM (Qwen2.5-7B-Instruct) → informe con fuentes citadas
```

## 7. Resultados, riesgos y limitaciones (Final)

*Pendiente.*

## 8. Cómo ejecutar

1. Descargar los datos como indica `data/README.md` y dejarlos en Google Drive.
2. `notebooks/00_prueba_modelos_candidatos.ipynb`: prueba mínima de los VLM candidatos (Sesión 2). Colab con GPU T4.
3. `notebooks/01_cp2_datos_particiones_linea_base.ipynb`: inventario, limpieza, particiones y línea base zero-shot (CP2). Colab con GPU T4; ajustar las rutas de la celda 2. Si Colab se desconecta durante la línea base, retoma donde se quedó.
4. `notebooks/02_cp3_qlora_finetuning.ipynb`: control de fondo, ajuste fino QLoRA (2-3 h en una T4), selección con validación, evaluación en prueba y BRACOL y análisis de errores (CP3). Usa los resultados del CP2 guardados en Drive; si Colab se desconecta, retoma desde el último punto de control.

## 9. Informe final (Final)

*Pendiente.*

## 10. Créditos y licencias

- Qwen2.5-VL-3B-Instruct: Qwen Research License (uso no comercial)
- Qwen3-VL-2B-Instruct (plan B) y Qwen2.5-7B-Instruct: Apache-2.0
- Coffee leaf dataset by phytosanitary class (Saposoa): CC BY 4.0
- BRACOL (versión revisada, formato YOLO): licencia por confirmar
- Manuales del INIA y el SENASA: documentos públicos, citados como fuente del corpus

## 11. Bitácora de entregas

| Entrega | PR | Tag | Fecha |
|---|---|---|---|
| CP1 | `#1` | `cp1` | 06/12/2026 |
| CP2 | `#2` | `cp2` | 13/12/2026 |
| CP3 | `#3` | `cp3` | 25/12/2026 |
| CP4 | | `cp4` | |
| Final | | `final` | |

## Cambios respecto al CP1

| Aspecto | Propuesta inicial del CP1 | Estado actual (CP2) | Motivo |
|---|---|---|---|
| Enfoque | Detección de lesiones con YOLO | Diagnóstico de la hoja con un VLM ajustado con QLoRA | Observación del profesor: el caso de uso es una foto estática por hoja, no tiempo real |
| Artículo base | Fragoso et al. (2025), *Applied Sciences* | Li et al. (2026), *Agronomy* 16(2):218 | Usa el mismo modelo (Qwen2.5-VL-3B) con LoRA en un problema análogo; validado por el profesor |
| Modelo | YOLOv8s / YOLO11n | Qwen2.5-VL-3B-Instruct; plan B Qwen3-VL-2B | Prueba en Colab: 2/3 zero-shot con 3,5 GB de VRAM pico en 4 bits; el plan B acertó 1/3 |
| Datos de entrenamiento | BRACOL (Brasil) | Saposoa (San Martín) | Región del cliente e incluye el ojo de gallo |
| Prueba externa | Saposoa | BRACOL (sana y roya) | Medir la generalización con hojas de otro origen |
| Partición | 70/20/10 por hoja | 1 070 / 214 / 214, estratificada y agrupada | Evitar la fuga de datos entre particiones |
| Línea base | YOLO-World zero-shot | El mismo VLM sin ajuste | Comparación directa con el modelo ajustado, como en el artículo base |
| Métricas | mAP | Exactitud, F1 macro y por clase, matriz de confusión, IC 95 %; recall de roya en BRACOL | La tarea pasó de detección a clasificación |

Todas las decisiones, con fecha y motivo, están en `docs/decisions.md`.
