"""Detector de rostros YOLO para la app.

Aplica a cada imagen el mismo ajuste con el que se entrenó (preprocessing.json guardado junto a
los pesos; gris replicado en 3 canales) antes de pasarla a YOLO. Las cajas se devuelven en
píxeles de la imagen original, que es de donde se recorta cada rostro (a color).

Además de la supresión de YOLO (NMS por IoU), se quitan las cajas ANIDADAS: una caja pequeña
casi entera dentro de otra de mayor confianza (p. ej. con umbral 0,25 el detector a veces marca
la cara y, dentro, una segunda caja más chica). El NMS no las elimina porque su IoU es bajo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.services.preprocessing import load_config, prepare_model_input

NESTED_THRESHOLD = 0.7  # fracción del área de la caja menor que debe quedar dentro de la mayor


def _area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def suppress_nested(faces: list[dict], threshold: float = NESTED_THRESHOLD) -> list[dict]:
    """Quita cajas cuya área queda >= threshold dentro de otra caja de mayor confianza."""
    kept: list[dict] = []
    for face in sorted(faces, key=lambda f: -f["confidence"]):
        b = face["box"]
        nested = False
        for k in kept:
            a = k["box"]
            inter = _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
            if inter >= threshold * min(_area(a), _area(b)):
                nested = True
                break
        if not nested:
            kept.append(face)
    return kept


class FaceDetector:
    def __init__(self, model_dir: str | Path, device: str = "cpu"):
        from ultralytics import YOLO

        model_dir = Path(model_dir)
        weights = model_dir / "best.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"No existe {weights}")
        self.name = model_dir.name
        self.config = load_config(model_dir)
        self.model = YOLO(str(weights))
        self.device = device

    def detect(self, image_bgr: np.ndarray, confidence: float, iou: float = 0.5,
               remove_nested: bool = True) -> list[dict]:
        """Devuelve [{'box': [x1, y1, x2, y2], 'confidence': float}, ...] ordenadas de izquierda a derecha."""
        model_input = prepare_model_input(image_bgr, self.config)
        result = self.model.predict(model_input, conf=confidence, iou=iou, imgsz=self.config["imgsz"],
                                    device=self.device, verbose=False)[0]
        boxes = result.boxes
        faces = [{"box": [float(v) for v in xyxy], "confidence": float(c)}
                 for xyxy, c in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())]
        if remove_nested:
            faces = suppress_nested(faces)
        return sorted(faces, key=lambda f: f["box"][0])
