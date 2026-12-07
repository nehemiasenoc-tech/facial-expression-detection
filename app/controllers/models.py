"""Rutas de información de los modelos cargados."""

from __future__ import annotations

import json

from fastapi import APIRouter, Request

from app import config
from app.schemas.responses import ModelsResponse
from app.services.classification import CLASSES

router = APIRouter(prefix="/api", tags=["modelos"])

CLASSES_ES = {"angry": "Enojo", "disgust": "Disgusto", "fear": "Miedo", "happy": "Alegría",
              "neutral": "Neutral", "sad": "Tristeza", "surprise": "Sorpresa"}


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _metrics() -> dict:
    """Métricas de test que se muestran junto a cada detector y modo (si ya existen en results/)."""
    out = {"detector": {}, "classifier": {}}
    ev = config.RESULTS_DIR / "detection" / "evaluation"
    for name in [*pipeline_detectors()]:
        arch = name.removesuffix("_face")
        for folder in (["test_corrected", "test"] if arch == "yolo11n" else [f"{arch}_test"]):
            m = _read_json(ev / folder / "metrics.json")
            if m:
                out["detector"][name] = {"map50": m.get("metrics/mAP50(B)"), "map50_95": m.get("metrics/mAP50-95(B)")}
                break
    clf = _read_json(config.CLASSIFICATION_RESULTS / "evaluation" / "metrics.json")
    if clf:
        out["classifier"] = {k.split("/", 1)[1]: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]}
                             for k, v in clf["results"].items() if k.startswith("test/")}
    return out


def pipeline_detectors() -> list[str]:
    return [d.name for d in config.detector_dirs()]


@router.get("/models", response_model=ModelsResponse)
def models(request: Request) -> dict:
    """Qué modelos están cargados, clases, umbral por defecto y métricas de test disponibles."""
    pipeline = request.app.state.pipeline
    clf = pipeline.classifier
    return {"classes": CLASSES, "classes_es": CLASSES_ES, "classifier_mode": clf.mode if clf else config.CLASSIFIER_MODE,
            "tasks": list(config.TASKS), "detectors": list(pipeline.detectors),
            "default_detector": pipeline.default_detector, "modes": clf.available_modes if clf else [],
            "default_confidence": config.DEFAULT_CONFIDENCE, "min_confidence": config.MIN_CONFIDENCE,
            "max_confidence": config.MAX_CONFIDENCE, "models": pipeline.status,
            "metrics": _metrics()}
