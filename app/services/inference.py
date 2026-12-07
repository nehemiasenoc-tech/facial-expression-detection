"""Inferencia integrada: imagen -> YOLO -> recorte de cada rostro -> MediaPipe -> CNN/MLP/fusión.

Recibe un arreglo de imagen BGR (no un archivo), para que la subida de imágenes y, más adelante,
la cámara usen exactamente la misma función.

Tareas (se eligen en cada petición):
  completo       detectar rostros y clasificar la expresión de cada uno
  deteccion      solo detectar rostros (evalúa el detector por separado)
  clasificacion  sin detector: la imagen entera se trata como UN rostro (para recortes de cara,
                 como los del conjunto de clasificación; evalúa el clasificador por separado)

Cada componente es opcional: si falta un modelo, la app sigue funcionando con lo disponible
y lo informa en status (p. ej. solo detección mientras el clasificador no esté entrenado).
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from app import config
from app.services.preprocessing import CROP_MARGIN, CROP_SIZE, crop_face_xyxy, crop_face_yolo, ensure_bgr3


class ExpressionPipeline:
    def __init__(self) -> None:
        self.detectors: dict = {}
        self.classifier = self.landmarker = None
        self.status: dict[str, dict] = {}
        self._lock = threading.Lock()  # MediaPipe y los modelos se usan de a una petición a la vez
        self._load()

    # ---------------------------------------------------------------- carga
    def _try(self, name: str, path: Path, loader):
        try:
            obj = loader()
            self.status[name] = {"loaded": True, "path": self._rel(path)}
            return obj
        except Exception as exc:  # noqa: BLE001 - se informa en /api/models
            self.status[name] = {"loaded": False, "path": self._rel(path), "error": str(exc)}
            return None

    @staticmethod
    def _rel(path: Path) -> str:
        try:
            return str(Path(path).resolve().relative_to(config.ROOT))
        except ValueError:
            return str(path)

    def _load(self) -> None:
        from app.services.detection import FaceDetector

        for d in config.detector_dirs():
            det = self._try(f"detector:{d.name}", d, lambda d=d: FaceDetector(d, config.DEVICE))
            if det is not None:
                self.detectors[d.name] = det

        def load_classifier():
            from app.services.classification import ExpressionClassifier
            return ExpressionClassifier(config.CNN_PATH, config.MLP_PATH, config.FUSION_PATH,
                                        mode=config.CLASSIFIER_MODE, device=config.DEVICE)
        self.classifier = self._try("classifier", config.CNN_PATH, load_classifier)
        if self.classifier is not None:
            self.status["classifier"].update({
                "mode": config.CLASSIFIER_MODE,
                "modes": self.classifier.available_modes,
                "mlp_features": (self.classifier.mlp_cfg or {}).get("features"),
            })
            if self.classifier.uses_landmarks:
                def load_landmarker():
                    from app.services.face_mesh import create_landmarker
                    return create_landmarker(config.FACE_LANDMARKER)
                self.landmarker = self._try("mediapipe", config.FACE_LANDMARKER, load_landmarker)

    @property
    def default_detector(self) -> str | None:
        return next(iter(self.detectors), None)

    # ---------------------------------------------------------------- predicción
    def predict(self, image: np.ndarray, confidence: float = config.DEFAULT_CONFIDENCE,
                task: str = "completo", detector: str | None = None, mode: str | None = None) -> dict:
        if task not in config.TASKS:
            raise ValueError(f"tarea desconocida {task!r}; válidas: {config.TASKS}")
        detector = detector or self.default_detector
        if task != "clasificacion" and detector not in self.detectors:
            raise RuntimeError(f"El detector {detector!r} no está cargado; revise /api/models")
        if task != "deteccion" and self.classifier is None:
            raise RuntimeError("El clasificador no está cargado; revise /api/models")
        mode = mode or (self.classifier.mode if self.classifier else None)
        if mode and self.classifier and mode not in self.classifier.available_modes:
            raise ValueError(f"El modo {mode!r} no está disponible; cargados: {self.classifier.available_modes}")

        image = ensure_bgr3(image)
        h, w = image.shape[:2]
        scale = 1.0
        if max(h, w) > config.MAX_IMAGE_SIDE:
            scale = config.MAX_IMAGE_SIDE / max(h, w)
            image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        with self._lock:
            if task == "clasificacion":
                ih, iw = image.shape[:2]
                detections = [{"box": [0.0, 0.0, float(iw), float(ih)], "confidence": None}]
            else:
                detections = self.detectors[detector].detect(image, confidence, config.DETECTION_IOU)
            t_det = time.perf_counter()
            faces = []
            for det in detections:
                face = {"box": [v / scale for v in det["box"]], "detection_confidence": det["confidence"],
                        "expression": None, "confidence": None, "probabilities": None, "source": None,
                        "landmarks_found": None, "by_model": None}
                if task != "deteccion":
                    if task == "clasificacion":
                        crop, _ = crop_face_yolo(image, None, CROP_MARGIN, CROP_SIZE)
                    else:
                        crop = crop_face_xyxy(image, det["box"], CROP_MARGIN, CROP_SIZE)
                    landmarks = None
                    if self.landmarker is not None:
                        from app.services.face_mesh import detect_landmarks
                        landmarks = detect_landmarks(self.landmarker, crop)
                        face["landmarks_found"] = landmarks is not None
                    face.update(self.classifier.predict(crop, landmarks, mode))
                faces.append(face)
        t_end = time.perf_counter()
        counts = Counter(f["expression"] for f in faces if f["expression"])
        return {"width": w, "height": h, "confidence_threshold": confidence, "task": task,
                "detector": None if task == "clasificacion" else detector,
                "mode": None if task == "deteccion" else mode,
                "faces": faces, "summary": dict(counts.most_common()),
                "timing_ms": {"detection": round((t_det - t0) * 1000, 1),
                              "classification": round((t_end - t_det) * 1000, 1),
                              "total": round((t_end - t0) * 1000, 1)}}
