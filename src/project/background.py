"""Prueba de fondo neutro (CP3): las mismas hojas de prueba sobre un fondo idéntico para todas.

El control de fondo mostró que en Saposoa el color del fondo casi delata la clase (92,1 %).
Este módulo separa la hoja del fondo (blanco liso en Saposoa) y la compone sobre un gris
neutro igual para todas las clases. Las fotos originales no se modifican: el resultado se
guarda en una carpeta nueva. Si el modelo ajustado mantiene su exactitud con el fondo
neutro, no depende del fondo para diagnosticar.

Requiere: numpy, opencv-python (incluido en Colab), pillow.
"""
from __future__ import annotations

NEUTRAL_RGB = (227, 227, 227)   # gris claro neutro (#E3E3E3), el mismo para las tres clases
WORK_SIDE = 1024                # lado mayor de trabajo y de salida (el modelo usa 768)


def leaf_mask(rgb):
    """Máscara de la hoja (uint8, 0 o 255) en una foto de una hoja sobre fondo claro.

    1. El fondo blanco y sus sombras tienen poca saturación; la hoja (verde, amarilla o
       parda) tiene más: umbral de Otsu sobre la saturación, con un mínimo de 40.
    2. Los píxeles muy oscuros también son hoja (lesiones necróticas).
    3. Cierre y apertura morfológicos, y se conserva la región más grande.
    4. Se rellenan los huecos internos (lesiones pálidas), salvo los que parecen fondo
       (poca saturación y mucha luz): esos son agujeros reales de la hoja.
    """
    import cv2
    import numpy as np

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    v = hsv[..., 2]
    otsu, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((s > max(otsu, 40)) | (v < 70)).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    # Relleno de huecos: inundación desde el borde sobre el complemento
    h, w = mask.shape
    flood = mask.copy()
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 255)
    holes = cv2.bitwise_not(flood)                          # píxeles encerrados por la hoja
    looks_background = (hsv[..., 1] < 25) & (v > 170)       # agujero real: se ve el fondo
    mask[(holes > 0) & ~looks_background] = 255
    return mask


def neutral_background(rgb, mask, color=NEUTRAL_RGB, feather: float = 1.5):
    """Compone la hoja sobre un fondo uniforme, con un borde suavizado de `feather` px."""
    import cv2
    import numpy as np

    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), feather)[..., None]
    bg = np.empty_like(rgb, dtype=np.float32)
    bg[:] = color
    out = rgb.astype(np.float32) * alpha + bg * (1.0 - alpha)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def load_rgb(path: str, side: int = WORK_SIDE):
    """Abre la foto respetando la rotación EXIF, en RGB y con lado mayor `side`."""
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((side, side))
        return np.asarray(im).copy()


def process(path: str, out_path: str, color=NEUTRAL_RGB, side: int = WORK_SIDE) -> dict:
    """Crea la versión con fondo neutro de una foto y devuelve datos para revisarla."""
    import os
    import numpy as np
    from PIL import Image

    rgb = load_rgb(path, side)
    mask = leaf_mask(rgb)
    out = neutral_background(rgb, mask, color)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(out).save(out_path, quality=95)
    area = float((mask > 0).mean())
    ys, xs = np.nonzero(mask)
    touches_border = bool(len(xs)) and (xs.min() == 0 or ys.min() == 0 or
                                        xs.max() == mask.shape[1] - 1 or ys.max() == mask.shape[0] - 1)
    return {"area_hoja": round(area, 4), "toca_borde": touches_border}
