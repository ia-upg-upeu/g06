# Registro de experimentos

| ID | Fecha | Modelo | Datos | Configuración | Métricas | Conclusión |
|---|---|---|---|---|---|---|
| E00 | 2026-12-12 | Qwen2.5-VL-3B-Instruct y Qwen3-VL-2B-Instruct, sin ajuste | 3 hojas de Saposoa (una por clase) | Zero-shot, prompt con las 3 clases; 4 bits NF4 y float16; T4 | Qwen2.5-VL-3B: 2/3 (3,5 GB pico en 4 bits; 7,1 GB en float16). Qwen3-VL-2B: 1/3 (2,3 GB) | Prueba de humo para elegir el modelo: cabe en la T4 y responde en el formato pedido. Se elige Qwen2.5-VL-3B (`notebooks/00_prueba_modelos_candidatos.ipynb`) |
| E01 | 2026-12-13 | Qwen2.5-VL-3B-Instruct, línea base sin ajuste | Prueba de Saposoa (n = 214) | Zero-shot, mismo prompt; float16, lotes de 8, imágenes a 768 px, `max_new_tokens=48`, decodificación voraz; T4 | Exactitud 64,0 % [IC 95 % 57,9–71,0]; F1 macro 60,8 % [55,6–66,9]; F1 sana 95,9 %, roya 26,9 %, ojo de gallo 59,6 %; recall de roya 19,4 %; 0 respuestas no reconocidas; 4 min 50 s; 8,1 GB pico | Separa sana de enferma, pero confunde roya con ojo de gallo (53 de 72 hojas con roya) (`notebooks/01_cp2_datos_particiones_linea_base.ipynb`) |
| E01-ext | 2026-12-13 | Qwen2.5-VL-3B-Instruct, línea base sin ajuste | BRACOL revisado, externo (100 sanas + 100 con roya) | Igual que E01 | Exactitud 52,0 % [45,0–59,0]; F1 macro 61,8 %; recall de sana 85,0 %; recall de roya 19,0 % | El fallo en la roya se repite fuera de Saposoa; las sanas bajan de 98,6 % a 85,0 % (brecha de dominio) |
| E02 | | Qwen2.5-VL-3B-Instruct + QLoRA | Entrenamiento (1 070) / validación (214) / prueba (214) | 4 bits NF4; LoRA r=8, α=16, dropout 0,05 en atención + MLP del LLM (sin capas 0-1 ni codificador visual); AdamW paginado 8 bits, lr 2e-4, coseno, calentamiento 3 %, 3 épocas, lote efectivo 8; 768 px; T4. Selección del punto de control por F1 macro en validación | *Pendiente (celda 10 del notebook)* | |
| E02-ext | | Igual que E02 | BRACOL externo (mismas 100 sanas + 100 con roya de E01-ext) | Igual que E02 | *Pendiente* | |
| E03 | | Regresión logística (control de fondo) | Entrenamiento (1 070) → prueba (214) | Solo el color de las 4 esquinas de la foto (18 % del lado) | *Pendiente* | |

**Comparación imagen por imagen (CP3):** prueba exacta de McNemar entre las predicciones de la línea base y las del modelo ajustado sobre las mismas imágenes.

**Intervalos de confianza:** bootstrap con 1 000 remuestreos sobre las predicciones de prueba (semilla 42).

**Resultados guardados (Google Drive, `IA UPEU/cafesano_cp2/`):** `linea_base_test_predicciones.csv`, `linea_base_metricas_test.json`, `linea_base_bracol_predicciones.csv`, `linea_base_metricas_bracol.json` y las figuras de las matrices de confusión.


**Resultados del CP3 (Google Drive, `IA UPEU/cafesano_cp3/`):** `control_fondo.json`, `hiperparametros.json`, `entrenamiento.json`, `perdida_entrenamiento.csv`, `validacion_puntos_control.csv`, `qlora_test_predicciones.csv`, `qlora_metricas_test.json`, `qlora_bracol_predicciones.csv`, `qlora_metricas_bracol.json`, `comparacion_linea_base_qlora.csv`, `errores_qlora_test.csv`, la carpeta `adaptador_final/` y las figuras.
