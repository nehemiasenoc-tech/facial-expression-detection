"""Configuración central de la app. Cada valor puede cambiarse con una variable de entorno.

Modelos esperados en models/ (una subcarpeta por modelo):
  yolo11n_face/best.pt + preprocessing.json       detector principal (gris gray3)
  yolo26n_face/best.pt + preprocessing.json       detector de comparación (opcional)
  face_landmarker/face_landmarker.task            MediaPipe
  cnn_expression/best.pt                          CNN de expresiones
  mlp_landmarks/best.pt                           MLP de puntos faciales
  fusion/best.pt                                  capa de fusión

CLASSIFIER_DIR permite usar directamente una carpeta de resultados de entrenamiento con la
estructura cnn/, mlp/, fusion/ (p. ej. results/classification/training) sin copiarla a models/.
Si falta algún modelo, la app arranca igual con lo que haya (p. ej. solo detección).
Todo detector de models/ (carpeta con best.pt y preprocessing.json de tipo "detector") se ofrece
en la interfaz; DETECTOR_DIR es el que aparece elegido por defecto.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def _path(env: str, default: Path) -> Path:
    return Path(os.environ[env]) if os.environ.get(env) else default


DETECTOR_DIR = _path("DETECTOR_DIR", MODELS / "yolo11n_face")


def detector_dirs() -> list[Path]:
    """Detectores disponibles: DETECTOR_DIR primero y luego los demás de models/."""
    import json

    found = [DETECTOR_DIR]
    for d in sorted(MODELS.glob("*/preprocessing.json")):
        try:
            is_detector = json.loads(d.read_text()).get("model") == "detector"
        except (OSError, ValueError):
            is_detector = False
        if is_detector and (d.parent / "best.pt").is_file() and d.parent.resolve() != DETECTOR_DIR.resolve():
            found.append(d.parent)
    return found

FACE_LANDMARKER = _path("FACE_LANDMARKER", MODELS / "face_landmarker" / "face_landmarker.task")

_clf_dir = os.environ.get("CLASSIFIER_DIR")
if _clf_dir:
    CNN_PATH = Path(_clf_dir) / "cnn" / "best.pt"
    MLP_PATH = Path(_clf_dir) / "mlp" / "best.pt"
    FUSION_PATH = Path(_clf_dir) / "fusion" / "best.pt"
else:
    CNN_PATH = _path("CNN_PATH", MODELS / "cnn_expression" / "best.pt")
    MLP_PATH = _path("MLP_PATH", MODELS / "mlp_landmarks" / "best.pt")
    FUSION_PATH = _path("FUSION_PATH", MODELS / "fusion" / "best.pt")

# Modo por defecto del clasificador (fusion | promedio | cnn | mlp); en la interfaz se puede cambiar.
# Se fija según el resultado de scripts/evaluate_models.py.
CLASSIFIER_MODE = os.environ.get("CLASSIFIER_MODE", "promedio")

DEFAULT_CONFIDENCE = 0.5      # valor inicial de la barra del umbral de detección
MIN_CONFIDENCE, MAX_CONFIDENCE = 0.05, 0.95
DETECTION_IOU = 0.5           # supresión de cajas solapadas (NMS)
MAX_UPLOAD_MB = 15
MAX_IMAGE_SIDE = 4096         # imágenes más grandes se reducen antes de procesar
DEVICE = os.environ.get("DEVICE", "cpu")

FRONTEND_DIR = ROOT / "frontend"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
# Carpeta de resultados del clasificador; de su evaluation/metrics.json se toma el F1 de cada modo.
CLASSIFICATION_RESULTS = _path("CLASSIFICATION_RESULTS", RESULTS_DIR / "classification")
TASKS = ("completo", "deteccion", "clasificacion")
