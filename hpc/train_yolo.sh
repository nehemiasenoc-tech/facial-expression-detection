#!/usr/bin/env bash
# Trabajo SLURM para entrenar un detector YOLO desde cero (por defecto YOLO11n) y evaluarlo en test.
#
# Enviar SIEMPRE desde la raíz del proyecto (los logs se escriben en logs/):
#     cd ~/facial_expression_project
#     sbatch hpc/train_yolo.sh
# Comparación con YOLO26n (mismas condiciones que YOLO11n: 300 épocas, paciencia 50), en CPU:
#     ARCH=yolo26n sbatch -p intel --gres=none -c 32 -t 12:00:00 -J yolo26_face hpc/train_yolo.sh
# Cambiar parámetros sin editar este archivo:
#     EPOCHS=300 PATIENCE=50 sbatch hpc/train_yolo.sh
#
# POR VALIDAR EN EL CLÚSTER antes del primer envío:
# - nombre de la partición GPU (según la clase: "gpu") -> sinfo
# - sintaxis de GPU: algunos clústeres usan --gres=gpu:l4:1 o --gpus=1 en vez de --gres=gpu:1
# - límites de tiempo, memoria y CPU por usuario -> sinfo / consultar al administrador
#
#SBATCH --job-name=yolo_face
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# Raíz del proyecto: por defecto, la carpeta desde donde se ejecutó sbatch.
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"

echo "Inicio: $(date) | Nodo: $(hostname) | Job: ${SLURM_JOB_ID:-local}"
echo "GPU asignada: ${CUDA_VISIBLE_DEVICES:-ninguna}"
nvidia-smi || echo "AVISO: nvidia-smi no disponible en este nodo"

# Entorno: módulo verificado en el clúster (module avail python -> Python/3.12.7).
module load Python/3.12.7
source .venv/bin/activate
python --version

python scripts/train_yolo.py \
  --project-root "$PROJECT_ROOT" \
  --arch "${ARCH:-yolo11n}" \
  --epochs "${EPOCHS:-300}" \
  --imgsz "${IMGSZ:-640}" \
  --batch "${BATCH:-16}" \
  --patience "${PATIENCE:-50}" \
  --workers "${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}" \
  --tag "${TAG:-}"

echo "Fin: $(date)"
