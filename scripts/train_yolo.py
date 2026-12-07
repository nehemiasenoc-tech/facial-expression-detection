"""Entrenamiento y evaluación del detector facial YOLO (desde cero) en HPC.

--arch elige la arquitectura, para comparar en igualdad de condiciones (mismos datos, épocas,
paciencia, semilla y tamaño de imagen):
  yolo11n   detector principal del proyecto (ya entrenado: 300 épocas, paciencia 50)
  yolo26n   arquitectura más reciente de Ultralytics (sin DFL y sin NMS), para comparación

Salidas:
  results/detection/training/<arch>_face/            pesos, results.csv, curvas
  results/detection/evaluation/<nombre>/metrics.json métricas de test + velocidad
     <nombre> = "test" para yolo11n (como el entrenamiento original) y "<arch>_test" para el resto
--tag separa corridas del mismo modelo (p. ej. --tag gpu -> <arch>_face_gpu y <arch>_gpu_test),
para comparar CPU frente a GPU sin sobrescribir resultados.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ARCHS = ("yolo11n", "yolo26n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--arch", choices=ARCHS, default="yolo11n")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=50, help="Épocas sin mejora antes de detener")
    parser.add_argument("--device", default=None, help="0, 1, cpu o vacío para autodetección")
    parser.add_argument("--tag", default="", help="sufijo para separar corridas, p. ej. gpu -> yolo26n_face_gpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    data_yaml = root / "data" / "detection" / "data.yaml"
    results = root / "results" / "detection"
    logs = root / "logs"
    results.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    if not data_yaml.is_file():
        raise FileNotFoundError("Primero ejecute scripts/prepare_detection.py")

    device = args.device or (0 if torch.cuda.is_available() else "cpu")
    suffix = f"_{args.tag}" if args.tag else ""
    run_name = f"{args.arch}_face{suffix}"
    eval_name = "test" if args.arch == "yolo11n" and not suffix else f"{args.arch}{suffix}_test"
    print(f"Arquitectura: {args.arch} | Dispositivo: {device}")
    # YAML arquitectónico: inicialización aleatoria, sin pesos COCO.
    model = YOLO(f"{args.arch}.yaml")
    t0 = time.time()
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        project=str(results / "training"),
        name=run_name,
        exist_ok=True,
        plots=True,
        save=True,
        patience=args.patience,
    )

    train_seconds = round(time.time() - t0, 1)
    best = results / "training" / run_name / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"No se encontró el modelo entrenado: {best}")
    evaluator = YOLO(str(best))
    m = evaluator.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        device=device,
        plots=True,
        project=str(results / "evaluation"),
        name=eval_name,
        exist_ok=True,
    )
    metrics = {k: round(float(v), 4) for k, v in m.results_dict.items()}
    metrics["speed_ms"] = {k: round(float(v), 2) for k, v in m.speed.items()}
    metrics["arch"] = args.arch
    metrics["device"] = str(device)
    metrics["hardware"] = torch.cuda.get_device_name(0) if device != "cpu" else platform.processor() or "cpu"
    metrics["cpu_threads"] = torch.get_num_threads()
    metrics["train_seconds"] = train_seconds
    metrics["tag"] = args.tag
    out = results / "evaluation" / eval_name / "metrics.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Entrenamiento y evaluación finalizados.")


if __name__ == "__main__":
    main()
