"""Evalúa y compara el clasificador de expresiones en val y test (solo imágenes revisadas).

Variantes comparadas, todas sobre las MISMAS imágenes:
  cnn             CNN sola (todas las imágenes)
  mlp             MLP sola, solo imágenes donde MediaPipe encontró la cara
  mlp+respaldo    MLP; si no hay puntos, CNN
  fusion          capa de fusión aprendida; si no hay puntos, CNN   <- modelo híbrido del proyecto
  promedio        promedio ponderado de probabilidades CNN/MLP (peso elegido en val); si no hay puntos, CNN

Para test se calcula además un intervalo de confianza del 95 % por bootstrap (1 000 remuestreos),
porque el test es pequeño (≈20-40 imágenes por clase).

Salidas en results/classification/evaluation/:
  comparison.csv / metrics.json      exactitud y F1 macro por variante y partición (+ IC 95 % en test)
  per_class_test.csv                 precisión, recall y F1 por clase y variante en test
  confusion_test_<variante>.png      matrices de confusión normalizadas por fila (test)
  predictions.csv                    predicción de cada variante por imagen (análisis de errores)

Uso, desde la raíz del proyecto (después de train_classifier.py --stage all):
    python scripts/evaluate_models.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite importar app/ desde scripts/

import numpy as np  # noqa: E402
import torch  # noqa: E402

from app.services.classification import (  # noqa: E402
    CLASSES, classification_metrics, confusion_matrix, load_checkpoint,
)
from train_classifier import pick_device, reviewed_inputs  # noqa: E402

VARIANTS = ("cnn", "mlp", "mlp+respaldo", "fusion", "promedio")


def bootstrap(y: np.ndarray, pred: np.ndarray, n: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    acc, f1 = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        m = classification_metrics(y[idx], pred[idx])
        acc.append(m["accuracy"])
        f1.append(m["macro_f1"])
    return {"accuracy_ci95": [round(float(np.percentile(acc, 2.5)), 4), round(float(np.percentile(acc, 97.5)), 4)],
            "macro_f1_ci95": [round(float(np.percentile(f1, 2.5)), 4), round(float(np.percentile(f1, 97.5)), 4)]}


def plot_confusion(path: Path, cm: np.ndarray, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicción")
    ax.set_ylabel("verdad")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--training", type=Path, default=ROOT / "results/classification/training")
    ap.add_argument("--out", type=Path, default=ROOT / "results/classification/evaluation")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    args = ap.parse_args()
    torch.set_num_threads(args.workers)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    z = reviewed_inputs(args.training / "cnn/best.pt", args.training / "mlp/best.pt", device, args.workers)
    head, fcfg = load_checkpoint(args.training / "fusion/best.pt", device)
    with torch.no_grad():
        fusion_logits = head(z["cnn_feat"].to(device), z["mlp_feat"].to(device)).cpu()
    found = z["found"]
    p_cnn = z["cnn_logits"].softmax(1).numpy()
    p_mlp = z["mlp_logits"].softmax(1).numpy()
    p_fus = fusion_logits.softmax(1).numpy()
    alpha = fcfg["late_fusion_alpha_cnn"]
    p_avg = alpha * p_cnn + (1 - alpha) * p_mlp
    fb = found[:, None]
    probs = {"cnn": p_cnn, "mlp": p_mlp, "mlp+respaldo": np.where(fb, p_mlp, p_cnn),
             "fusion": np.where(fb, p_fus, p_cnn), "promedio": np.where(fb, p_avg, p_cnn)}
    preds = {k: v.argmax(1) for k, v in probs.items()}
    y, part = z["y"], z["partition"]

    comparison, metrics, per_class = [], {}, []
    for split in ("val", "test"):
        for v in VARIANTS:
            mask = (part == split) & (found if v == "mlp" else True)
            m = classification_metrics(y[mask], preds[v][mask])
            row = {"partition": split, "variant": v, "n": m["n"], "accuracy": round(m["accuracy"], 4),
                   "macro_f1": round(m["macro_f1"], 4)}
            if split == "test":
                row.update(bootstrap(y[mask], preds[v][mask]))
                for c, pc in m["per_class"].items():
                    per_class.append({"variant": v, "class": c, **{k: round(x, 4) if isinstance(x, float) else x
                                                                     for k, x in pc.items()}})
                plot_confusion(args.out / f"confusion_test_{v.replace('+', '_')}.png",
                               confusion_matrix(y[mask], preds[v][mask]),
                               f"{v} — test (exactitud {m['accuracy']:.3f}, F1 macro {m['macro_f1']:.3f})")
            comparison.append(row)
            metrics[f"{split}/{v}"] = {**m, **{k: row[k] for k in row if k.endswith("ci95")}}
    with (args.out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["partition", "variant", "n", "accuracy", "macro_f1", "accuracy_ci95", "macro_f1_ci95"]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(comparison)
    with (args.out / "per_class_test.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_class[0]))
        wr.writeheader()
        wr.writerows(per_class)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["crop", "partition", "label", "mediapipe_found", *VARIANTS])
        for i, r in enumerate(z["rows"]):
            if part[i] in ("val", "test"):
                wr.writerow([r["crop"], part[i], r["label"], int(found[i]), *[CLASSES[preds[v][i]] for v in VARIANTS]])
    (args.out / "metrics.json").write_text(json.dumps(
        {"late_fusion_alpha_cnn": alpha, "results": metrics}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{'partición':9s} {'variante':13s} {'n':>4s} {'exactitud':>9s} {'F1 macro':>9s}  IC95 F1 (test)")
    for r in comparison:
        print(f"{r['partition']:9s} {r['variant']:13s} {r['n']:4d} {r['accuracy']:9.4f} {r['macro_f1']:9.4f}  "
              f"{r.get('macro_f1_ci95', '')}")
    print("Resultados en:", args.out)


if __name__ == "__main__":
    main()
