"""Puntos faciales con MediaPipe Face Landmarker, compartido entre scripts/ y la API.

MediaPipe 1.x solo ofrece la API "Tasks" (ya no existe mp.solutions.face_mesh).
Modelo: models/face_landmarker/face_landmarker.task (oficial de Google, float16).

Por rostro se obtienen:
  * 478 puntos (x, y, z): x, y normalizados a la imagen [0, 1]; z relativa en la escala de x.
  * 52 blendshapes en [0, 1] (sonrisa, ceño, apertura de mandíbula, ...).

normalize_landmarks() hace que los puntos no dependan de la posición, el tamaño ni la
inclinación de la cabeza en el plano. La usan extract_landmarks.py (entrenamiento) y la
app (inferencia), así que ambas normalizan exactamente igual.

Este módulo solo importa MediaPipe al crear el detector, para que normalize_landmarks()
pueda usarse sin tener MediaPipe instalado (por ejemplo, en el HPC).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

N_POINTS = 478
N_BLENDSHAPES = 52
NOSE_TIP, EYE_RIGHT_OUTER, EYE_LEFT_OUTER = 1, 33, 263
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "face_landmarker" / "face_landmarker.task"


def normalize_landmarks(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normaliza (478, 3): centro en la punta de la nariz, escala por la distancia entre los
    extremos externos de los ojos y rotación para dejar los ojos horizontales."""
    p = points.astype(np.float32).copy()
    p[:, 0] *= width          # a píxeles para no deformar si la imagen no es cuadrada
    p[:, 1] *= height
    p[:, 2] *= width          # MediaPipe expresa z en la misma escala que x
    p -= p[NOSE_TIP]
    eye = p[EYE_LEFT_OUTER, :2] - p[EYE_RIGHT_OUTER, :2]
    scale = float(np.linalg.norm(eye)) or 1.0
    ang = -np.arctan2(eye[1], eye[0])
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
    p[:, :2] = p[:, :2] @ rot.T
    return p / scale


def create_landmarker(model_path: str | Path = DEFAULT_MODEL, num_faces: int = 1):
    """Crea un FaceLandmarker en modo imagen con blendshapes. Usar con `with` o llamar a .close()."""
    from mediapipe.tasks.python import BaseOptions, vision

    if not Path(model_path).is_file():
        raise FileNotFoundError(f"No existe el modelo de MediaPipe: {model_path}")
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=num_faces,
        output_face_blendshapes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect_landmarks(landmarker, image_bgr: np.ndarray) -> dict | None:
    """Ejecuta MediaPipe sobre un recorte BGR. Devuelve None si no encuentra la cara, o un dict con
    raw (478, 3), norm (478, 3), blendshapes (52,) y blendshape_names."""
    import mediapipe as mp

    rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return None
    raw = np.array([[q.x, q.y, q.z] for q in result.face_landmarks[0]], dtype=np.float32)
    blend = np.zeros(N_BLENDSHAPES, dtype=np.float32)
    names: list[str] = []
    if result.face_blendshapes:
        cats = result.face_blendshapes[0]
        blend[:] = [c.score for c in cats]
        names = [c.category_name for c in cats]
    return {"raw": raw, "norm": normalize_landmarks(raw, rgb.shape[1], rgb.shape[0]),
            "blendshapes": blend, "blendshape_names": names}
