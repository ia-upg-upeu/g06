# Datos

Los datos completos **no** se versionan.

| Conjunto | Fuente / enlace | Licencia | Tamaño | Uso |
|---|---|---|---|---|
| Coffee leaf dataset by phytosanitary class (Saposoa, San Martín), v2 | https://doi.org/10.17632/mfpxg4y65r.2 | CC BY 4.0 | 1 499 imágenes recibidas, 1 498 útiles (sana, roya y ojo de gallo) | entrenamiento / validación / prueba |
| BRACOL, versión revisada en formato YOLO (Brasil) | Mendeley Data / Roboflow | por confirmar | 1 744 imágenes; 200 muestreadas (100 sanas, 100 con roya) | solo prueba externa |
| Manuales del INIA y el SENASA | sitios oficiales | documentos públicos | — | corpus RAG (no entrena) |

**Descarga:**
1. Saposoa: abrir el DOI y pulsar *Download All*. Descomprimir en Google Drive; se esperan tres carpetas de clase (`Sanas/`, `Roya/`, `Ojo_Gallo/`).
2. BRACOL: descargar la versión en formato YOLO y dejarla en una carpeta de Drive cuyo nombre empiece con `BRACOL`.
3. Ajustar las rutas en la celda 2 de `notebooks/01_cp2_datos_particiones_linea_base.ipynb`.

**Particiones:** `splits/saposoa_particiones.csv`, una fila por imagen (1 498), con `ruta_relativa`, `clase`, `particion` (`train`/`val`/`test`), `grupo`, `md5`, `ancho` y `alto`. La partición de prueba no se usa para entrenar ni para elegir hiperparámetros.

La carpeta `data/sample/` puede contener pocos ejemplos pequeños (anonimizados) para pruebas y demostración.
