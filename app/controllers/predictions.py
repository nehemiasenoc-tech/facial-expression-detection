"""Rutas de predicción."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app import config
from app.schemas.responses import PredictionResponse

router = APIRouter(prefix="/api", tags=["predicción"])
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, image: UploadFile = File(...),
                  confidence: float = Form(config.DEFAULT_CONFIDENCE),
                  task: str = Form("completo"),
                  detector: str | None = Form(None),
                  mode: str | None = Form(None)) -> dict:
    """Detecta los rostros de una imagen y/o estima la expresión de cada uno.

    - task: completo (detección + expresión), deteccion (solo cajas) o clasificacion
      (sin detector: la imagen entera es un rostro).
    - detector: carpeta de models/ (p. ej. yolo11n_face, yolo26n_face); por defecto el principal.
    - mode: fusion, promedio, cnn o mlp; por defecto CLASSIFIER_MODE.
    """
    if not config.MIN_CONFIDENCE <= confidence <= config.MAX_CONFIDENCE:
        raise HTTPException(422, f"El umbral debe estar entre {config.MIN_CONFIDENCE} y {config.MAX_CONFIDENCE}")
    if task not in config.TASKS:
        raise HTTPException(422, f"Tarea desconocida; válidas: {', '.join(config.TASKS)}")
    if image.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "Formato no admitido: use JPG, PNG, WEBP o BMP")
    data = await image.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"La imagen supera {config.MAX_UPLOAD_MB} MB")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "No se pudo leer la imagen")
    pipeline = request.app.state.pipeline
    try:
        return await run_in_threadpool(pipeline.predict, bgr, confidence, task, detector or None, mode or None)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
