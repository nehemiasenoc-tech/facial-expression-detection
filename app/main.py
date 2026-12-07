"""Punto de entrada de la API FastAPI. Se ejecuta en la laptop, no en el HPC.

    uvicorn app.main:app --reload            # desde la raíz del proyecto
    abrir http://127.0.0.1:8000              # interfaz web
    http://127.0.0.1:8000/docs               # documentación interactiva de la API

Los modelos se cargan una sola vez al arrancar (no por cada imagen).
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import config
from app.controllers import models, predictions
from app.services.inference import ExpressionPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = ExpressionPipeline()
    for name, st in app.state.pipeline.status.items():
        print(f"[modelos] {name}: {'cargado' if st['loaded'] else 'NO cargado'} ({st.get('error', st['path'])})")
    yield


app = FastAPI(title="Detección de rostros y expresiones faciales", version="1.0", lifespan=lifespan)
app.include_router(predictions.router)
app.include_router(models.router)
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
