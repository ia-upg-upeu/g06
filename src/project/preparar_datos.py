"""Preparación de datos del CP2 (CafeSano-IA, g06).

Inventario, limpieza, detección de duplicados y partición sin fuga del dataset de
hojas de café de Saposoa (Mendeley, DOI 10.17632/mfpxg4y65r.2).

Uso:
    python -m project.preparar_datos --datos "/ruta/Coffee leaf dataset" --salida data/splits

Genera:
    inventario_saposoa.csv    una fila por archivo (legible, tamaño, cámara, fecha EXIF, MD5, pHash)
    saposoa_particiones.csv   una fila por imagen limpia, con su partición (train/val/test) y su grupo

Es la misma lógica de las celdas 2 a 5 de notebooks/01_cp2_datos_particiones_linea_base.ipynb.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import unicodedata

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

CLASES = ["sana", "roya", "ojo de gallo"]
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
PATRONES = {
    "sana": ["sana", "sano", "healthy", "saludable"],
    "roya": ["roya", "rust"],
    "ojo de gallo": ["ojo", "gallo", "mycena", "spot"],
}


def norm(s: str) -> str:
    """Minúsculas, sin tildes y sin guiones, para comparar nombres de carpetas."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return s.replace("_", " ").replace("-", " ")


def clase_de_carpeta(nombre: str) -> str | None:
    n = norm(nombre)
    for clase, pats in PATRONES.items():
        if any(p in n for p in pats):
            return clase
    return None


def listar_imagenes(raiz_datos: str) -> pd.DataFrame:
    filas = []
    for raiz, _, archivos in os.walk(raiz_datos):
        clase = clase_de_carpeta(os.path.basename(raiz))
        if clase is None:
            continue
        for f in sorted(archivos):
            if f.lower().endswith(EXT):
                filas.append({"ruta": os.path.join(raiz, f), "clase": clase, "archivo": f})
    return pd.DataFrame(filas)


def describir(ruta: str) -> dict:
    """Verifica que la imagen se pueda abrir y calcula metadatos y huellas."""
    import imagehash

    d = {"legible": True, "ancho": None, "alto": None, "camara": None, "fecha_exif": None,
         "md5": None, "phash": None, "error": None}
    try:
        with open(ruta, "rb") as fh:
            d["md5"] = hashlib.md5(fh.read()).hexdigest()
        with Image.open(ruta) as im:
            im.verify()
        with Image.open(ruta) as im:
            exif = im.getexif()
            d["camara"] = (str(exif.get(271, "")) + " " + str(exif.get(272, ""))).strip() or None
            d["fecha_exif"] = exif.get(306)
            im = ImageOps.exif_transpose(im).convert("RGB")
            d["ancho"], d["alto"] = im.size
            d["phash"] = str(imagehash.phash(im))
    except Exception as e:  # archivo dañado o formato no reconocido
        d["legible"], d["error"] = False, f"{type(e).__name__}: {e}"[:200]
    return d


def inventario(raiz_datos: str) -> pd.DataFrame:
    inv = listar_imagenes(raiz_datos)
    info = pd.DataFrame([describir(r) for r in inv.ruta])
    return pd.concat([inv, info], axis=1)


def distancias_phash(hashes: pd.Series) -> np.ndarray:
    bits = np.array([[int(b) for b in bin(int(h, 16))[2:].zfill(64)] for h in hashes], dtype=np.uint8)
    return (bits[:, None, :] != bits[None, :, :]).sum(-1)


def umbral_calibrado(D: np.ndarray, clases: np.ndarray, maximo: int = 6) -> int:
    """Umbral más alto sin pares entre clases distintas.

    Las clases de Saposoa se fotografiaron en días distintos, así que un par "casi idéntico"
    entre clases no puede ser la misma foto: es un falso positivo del hash (control negativo).
    Devuelve -1 si ni siquiera la distancia 0 está libre de pares entre clases.
    """
    sup = np.triu(np.ones(D.shape, dtype=bool), k=1)
    distinta = clases[:, None] != clases[None, :]
    return min(int(D[sup & distinta].min()) - 1, maximo)


def agrupar(D: np.ndarray, clases: np.ndarray, umbral: int) -> np.ndarray:
    """Union-find: las fotos casi idénticas de la misma clase forman un grupo."""
    n = len(clases)
    padre = list(range(n))

    def raiz(a: int) -> int:
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a

    if umbral >= 0:
        sup = np.triu(np.ones(D.shape, dtype=bool), k=1)
        i, j = np.where(sup & (clases[:, None] == clases[None, :]) & (D <= umbral))
        for a, b in zip(i, j):
            ra, rb = raiz(a), raiz(b)
            if ra != rb:
                padre[rb] = ra
    return np.array([raiz(k) for k in range(n)])


def limpiar(inv: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Quita ilegibles y duplicados; devuelve las imágenes limpias con su grupo y el umbral usado."""
    ok = inv[inv.legible].reset_index(drop=True)
    conflicto_md5 = ok.groupby("md5").clase.nunique().loc[lambda s: s > 1].index
    clases = ok.clase.to_numpy(dtype=object)
    D = distancias_phash(ok.phash)
    umbral = umbral_calibrado(D, clases)
    ok["grupo"] = agrupar(D, clases, umbral)
    conflicto_grupo = ok.groupby("grupo").clase.nunique().loc[lambda s: s > 1].index
    limpio = ok[~ok.grupo.isin(conflicto_grupo) & ~ok.md5.isin(conflicto_md5)]
    return limpio.drop_duplicates("md5", keep="first").reset_index(drop=True), umbral


def particionar(df: pd.DataFrame, semilla: int = 42) -> pd.DataFrame:
    """≈ 70/15/15 estratificado por clase y agrupado (ningún grupo cruza particiones)."""
    from sklearn.model_selection import StratifiedGroupKFold

    df = df.copy()
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=semilla)
    resto_idx, test_idx = next(sgkf.split(df, df.clase.values, df.grupo.values))
    resto = df.iloc[resto_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=semilla)
    _, va_rel = next(sgkf2.split(resto, resto.clase.values, resto.grupo.values))
    df["particion"] = "train"
    df.loc[df.index[test_idx], "particion"] = "test"
    df.loc[resto.index[va_rel], "particion"] = "val"
    assert (df.groupby("grupo").particion.nunique() == 1).all(), "Un grupo cruza particiones"
    assert df.md5.is_unique, "Quedó un duplicado exacto"
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", required=True, help="Carpeta del dataset de Saposoa (con una carpeta por clase)")
    ap.add_argument("--salida", default="data/splits", help="Carpeta donde se guardan los CSV")
    ap.add_argument("--semilla", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)
    inv = inventario(args.datos)
    inv.to_csv(os.path.join(args.salida, "inventario_saposoa.csv"), index=False)
    limpio, umbral = limpiar(inv)
    part = particionar(limpio, args.semilla)
    part["ruta_relativa"] = part.ruta.map(lambda r: os.path.relpath(r, args.datos))
    cols = ["ruta_relativa", "clase", "particion", "grupo", "md5", "ancho", "alto"]
    part[cols].to_csv(os.path.join(args.salida, "saposoa_particiones.csv"), index=False)

    print(f"Imágenes: {len(inv)} · legibles: {int(inv.legible.sum())} · limpias: {len(part)} · umbral pHash: {umbral}")
    print(pd.crosstab(part.clase, part.particion).reindex(index=CLASES, columns=["train", "val", "test"]))


if __name__ == "__main__":
    main()
