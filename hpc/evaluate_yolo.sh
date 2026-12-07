#!/usr/bin/env bash
# Trabajo SLURM: reevalúa un detector entrenado (por defecto models/yolo11n_face/best.pt) en test.
# MODEL elige la carpeta de models/ (p. ej. MODEL=yolo26n_face NAME=yolo26n_test).
# Se usa tras corregir etiquetas de test sin volver a entrenar (p. ej. la caja falsa del 05/12/2026).
#
# Enviar desde la raíz del proyecto:
#     cd ~/facial_expression_project
#     sbatch hpc/evaluate_yolo.sh
# Resultados: results/detection/evaluation/${NAME:-test_corrected}/ y el log en logs/.
#
#SBATCH --job-name=yolo_eval
#SBATCH --partition=intel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"
echo "Inicio: $(date) | Nodo: $(hostname) | Job: ${SLURM_JOB_ID:-local}"

module load Python/3.12.7
source .venv/bin/activate

python - <<'EOF'
import json
from pathlib import Path
from ultralytics import YOLO

import os
name = os.environ.get("NAME", "test_corrected")
model = YOLO(f"models/{os.environ.get('MODEL', 'yolo11n_face')}/best.pt")
m = model.val(data="data/detection/data.yaml", split="test", imgsz=640, device="cpu", plots=True,
              project=str(Path("results/detection/evaluation").resolve()), name=name, exist_ok=True)
res = {k: round(float(v), 4) for k, v in m.results_dict.items()}
res["speed_ms"] = {k: round(float(v), 2) for k, v in m.speed.items()}
res["arch"] = os.environ.get("MODEL", "yolo11n_face").removesuffix("_face")
res["device"] = "cpu"
out = Path("results/detection/evaluation") / name / "metrics.json"
out.write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
EOF

echo "Fin: $(date)"
