"""Preprocesamiento compartido entre entrenamiento (scripts/) y la API (app/).

Regla del proyecto: cada modelo recibe en la app EXACTAMENTE el mismo tipo de imagen
con el que se entrenó. El ajuste de cada modelo se guarda junto a sus pesos en
`preprocessing.json` y se aplica con las funciones de este módulo. Así, el
entrenamiento y la inferencia usan la misma conversión y no pueden desincronizarse.

Modos de color:
- "gray3": escala de grises replicada en 3 canales (R = G = B). Decidido para el detector.
- "color": BGR original de 3 canales.

Recorte facial para la clasificación (CNN y MediaPipe), decidido el 6 de diciembre de 2026
con scripts/check_mediapipe_margin.py: cuadrado centrado en la caja del rostro, lado =
max(ancho, alto) * (1 + 2 * margen), margen 0.15, borde replicado si se sale de la imagen,
224 x 224 px, tomado SIEMPRE de la imagen original a color.

Este módulo solo depende de NumPy y OpenCV, para que pueda importarse tanto desde
los scripts de entrenamiento como desde la futura API.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

COLOR_MODES = ("gray3", "color")
GRAY_CONVERSION = "cv2.COLOR_BGR2GRAY"  # 0.299 R + 0.587 G + 0.114 B
CONFIG_NAME = "preprocessing.json"
CONFIG_VERSION = 1

CROP_MARGIN = 0.15
CROP_SIZE = 224


# --------------------------------------------------------------------- lectura
def read_image_bgr(path: str | Path) -> np.ndarray:
    """Lee una imagen como BGR uint8 de 3 canales.

    Se usa cv2.imread, igual que el cargador de Ultralytics, para que el dataset
    preparado y el entrenamiento lean las imágenes de la misma forma (incluida la
    orientación EXIF, que cv2.imread aplica por defecto).
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"No se pudo leer la imagen: {path}")
    return image


def ensure_bgr3(image: np.ndarray) -> np.ndarray:
    """Normaliza una imagen a BGR uint8 de 3 canales (acepta gris 2D y BGRA)."""
    if image.dtype != np.uint8:
        raise ValueError(f"Se esperaba uint8 y se recibió {image.dtype}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Forma de imagen no soportada: {image.shape}")


# --------------------------------------------------------------------- color
def to_gray3(image: np.ndarray) -> np.ndarray:
    """Convierte a escala de grises (luminancia de OpenCV) replicada en 3 canales."""
    bgr = ensure_bgr3(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.merge([gray, gray, gray])


def apply_color_mode(image: np.ndarray, color_mode: str) -> np.ndarray:
    """Aplica el modo de color de un modelo. Única puerta de entrada para el color."""
    if color_mode == "gray3":
        return to_gray3(image)
    if color_mode == "color":
        return ensure_bgr3(image)
    raise ValueError(f"Modo de color desconocido: {color_mode!r}; válidos: {COLOR_MODES}")


# --------------------------------------------------------------------- tamaño
def limit_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    """Reduce la imagen (sin deformarla) si su lado mayor supera max_side; nunca amplía.
    Las etiquetas YOLO están normalizadas, así que no cambian."""
    if max_side <= 0:
        return image
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------- ajuste del modelo
def make_config(model: str, color_mode: str, imgsz: int, **extra) -> dict:
    if color_mode not in COLOR_MODES:
        raise ValueError(f"Modo de color desconocido: {color_mode!r}")
    return {
        "version": CONFIG_VERSION,
        "model": model,
        "color_mode": color_mode,
        "conversion": GRAY_CONVERSION if color_mode == "gray3" else "none",
        "channels": 3,
        "imgsz": int(imgsz),
        **extra,
    }


def save_config(config: dict, directory: str | Path) -> Path:
    path = Path(directory) / CONFIG_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_config(path: str | Path) -> dict:
    """Carga preprocessing.json (acepta la ruta del archivo o de su carpeta) y lo valida."""
    path = Path(path)
    if path.is_dir():
        path = path / CONFIG_NAME
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("version") != CONFIG_VERSION:
        raise ValueError(f"Versión de {CONFIG_NAME} no soportada: {config.get('version')}")
    if config.get("color_mode") not in COLOR_MODES:
        raise ValueError(f"color_mode inválido en {path}: {config.get('color_mode')!r}")
    return config


def prepare_model_input(image: np.ndarray, config: dict) -> np.ndarray:
    """Prepara una imagen o fotograma para un modelo según su preprocessing.json.
    La usará la API (subida de imagen y cámara); el redimensionado a imgsz lo hace YOLO."""
    return apply_color_mode(image, config["color_mode"])


# --------------------------------------------------------------------- recorte facial (clasificación)
def square_crop(image: np.ndarray, cx: float, cy: float, box_w: float, box_h: float,
                margin: float = CROP_MARGIN) -> tuple[np.ndarray, bool]:
    """Recorte cuadrado centrado en (cx, cy) con lado max(box_w, box_h) * (1 + 2 * margin), en píxeles.

    Si el cuadrado se sale de la imagen, se completa replicando los píxeles del borde
    (cv2.BORDER_REPLICATE). Devuelve el recorte y si fue necesario rellenar.
    """
    h, w = image.shape[:2]
    side = max(box_w, box_h) * (1 + 2 * margin)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    pad = (max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w))
    if any(pad):
        image = cv2.copyMakeBorder(image, *pad, cv2.BORDER_REPLICATE)
        x0, x1, y0, y1 = x0 + pad[2], x1 + pad[2], y0 + pad[0], y1 + pad[0]
    return image[y0:y1, x0:x1], any(pad)


def resize_square(image: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Lleva un recorte cuadrado a size x size (INTER_AREA al reducir, INTER_CUBIC al ampliar)."""
    interp = cv2.INTER_AREA if image.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(image, (size, size), interpolation=interp)


def crop_face_yolo(image: np.ndarray, box: tuple[float, float, float, float] | None,
                   margin: float = CROP_MARGIN, size: int = CROP_SIZE) -> tuple[np.ndarray, bool]:
    """Recorte facial a partir de una caja YOLO normalizada (x_centro, y_centro, ancho, alto).

    Con box=None se usa la imagen completa llevada a cuadrado, sin margen extra
    (imágenes que ya son solo el rostro, como JAFFE).
    """
    image = ensure_bgr3(image)
    h, w = image.shape[:2]
    if box is None:
        crop, padded = square_crop(image, w / 2, h / 2, w, h, margin=0.0)
    else:
        crop, padded = square_crop(image, box[0] * w, box[1] * h, box[2] * w, box[3] * h, margin)
    return resize_square(crop, size), padded


def crop_face_xyxy(image: np.ndarray, box_xyxy: tuple[float, float, float, float],
                   margin: float = CROP_MARGIN, size: int = CROP_SIZE) -> np.ndarray:
    """Recorte facial a partir de una caja en píxeles (x1, y1, x2, y2), como la que devuelve YOLO en la app."""
    x1, y1, x2, y2 = box_xyxy
    crop, _ = square_crop(ensure_bgr3(image), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, margin)
    return resize_square(crop, size)
