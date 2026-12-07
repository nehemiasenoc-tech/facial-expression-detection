#!/usr/bin/env bash
# Trabajo SLURM: entrena el clasificador de expresiones (CNN, MLP y fusión) y lo evalúa en test.
#
# Enviar SIEMPRE desde la raíz del proyecto (los logs se escriben en logs/):
#     cd ~/facial_expression_project
#     sbatch hpc/train_classifier.sh
# Si las GPU están ocupadas, en CPU (partición intel, 32 núcleos):
#     sbatch -p intel --gres=none -c 32 -t 12:00:00 hpc/train_classifier.sh
# Cambiar parámetros sin editar este archivo:
#     STAGE=cnn EPOCHS=60 PATIENCE=15 sbatch hpc/train_classifier.sh
#   STAGE: all (defecto) | cnn | mlp | fusion | eval (solo evaluate_models.py)
#
#SBATCH --job-name=expr_clf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"
STAGE="${STAGE:-all}"

echo "Inicio: $(date) | Nodo: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Etapa: $STAGE"
echo "GPU asignada: ${CUDA_VISIBLE_DEVICES:-ninguna} | CPU: ${SLURM_CPUS_PER_TASK:-?}"
nvidia-smi || echo "Sin GPU en este nodo: se entrenará en CPU"

module load Python/3.12.7
source .venv/bin/activate
python --version

if [ "$STAGE" != "eval" ]; then
  python scripts/train_classifier.py \
    --stage "$STAGE" \
    --epochs-cnn "${EPOCHS:-40}" \
    --patience-cnn "${PATIENCE:-10}" \
    --batch-cnn "${BATCH:-128}" \
    --workers "${SLURM_CPUS_PER_TASK:-8}"
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "eval" ] || [ "$STAGE" = "fusion" ]; then
  python scripts/evaluate_models.py --workers "${SLURM_CPUS_PER_TASK:-8}"
fi

echo "Fin: $(date)"
