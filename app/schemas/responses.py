"""Esquemas JSON de las respuestas de la API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FaceResult(BaseModel):
    box: list[float] = Field(description="Caja del rostro en píxeles de la imagen original: x1, y1, x2, y2")
    detection_confidence: float | None = Field(None, description="Confianza del detector YOLO (None sin detector)")
    expression: str | None = Field(None, description="Expresión estimada (None si el clasificador no está cargado)")
    confidence: float | None = Field(None, description="Probabilidad de la expresión estimada")
    probabilities: dict[str, float] | None = Field(None, description="Probabilidad de cada una de las 7 clases")
    source: str | None = Field(None, description="Qué modelo decidió: fusion, promedio, mlp o cnn (respaldo)")
    landmarks_found: bool | None = Field(None, description="Si MediaPipe encontró los puntos del rostro")
    by_model: dict[str, dict] | None = Field(None, description="Expresión y probabilidad según cada modelo disponible")


class PredictionResponse(BaseModel):
    width: int
    height: int
    confidence_threshold: float
    task: str
    detector: str | None
    mode: str | None
    faces: list[FaceResult]
    summary: dict[str, int] = Field(description="Número de rostros por expresión")
    timing_ms: dict[str, float]


class ModelsResponse(BaseModel):
    classes: list[str]
    classes_es: dict[str, str]
    classifier_mode: str
    tasks: list[str]
    detectors: list[str]
    default_detector: str | None
    modes: list[str]
    default_confidence: float
    min_confidence: float
    max_confidence: float
    models: dict[str, dict]
    metrics: dict[str, dict]
