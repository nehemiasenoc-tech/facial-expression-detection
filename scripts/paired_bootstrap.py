"""Bootstrap pareado: ¿la diferencia de F1 macro entre dos variantes del clasificador es real o azar?

Los intervalos de evaluate_models.py son de cada variante por separado y se solapan. Aquí se remuestrean
las MISMAS imágenes de prueba para las dos variantes a la vez y se mide la diferencia de F1 macro en cada
repetición: si su intervalo del 95 % contiene el 0, la diferencia no es significativa.

Entrada:  results/classification/evaluation/predictions.csv  (de evaluate_models.py)
Salida:   results/classification/evaluation/paired_bootstrap.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

PAIRS = [("fusion", "cnn"), ("promedio", "cnn"), ("fusion", "promedio"), ("cnn", "mlp+respaldo")]


def macro_f1(y: np.ndarray, p: np.ndarray, n_classes: int) -> float:
    f1 = []
    for k in range(n_classes):
        tp = np.sum((p == k) & (y == k))
        fp = np.sum((p == k) & (y != k))
        fn = np.sum((p != k) & (y == k))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=root / "results/classification/evaluation/predictions.csv")
    parser.add_argument("--partition", default="test")
    parser.add_argument("--repeats", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [r for r in csv.DictReader(open(args.predictions, encoding="utf-8")) if r["partition"] == args.partition]
    classes = sorted({r["label"] for r in rows})
    idx = {c: i for i, c in enumerate(classes)}
    y = np.array([idx[r["label"]] for r in rows])
    pred = {v: np.array([idx.get(r[v], -1) for r in rows]) for pair in PAIRS for v in pair}

    rng = np.random.default_rng(args.seed)
    samples = [rng.integers(0, len(y), len(y)) for _ in range(args.repeats)]
    out = []
    for a, b in PAIRS:
        diffs = np.array([macro_f1(y[i], pred[a][i], len(classes)) - macro_f1(y[i], pred[b][i], len(classes)) for i in samples])
        row = {
            "a": a, "b": b, "n": len(y),
            "diff_macro_f1": round(macro_f1(y, pred[a], len(classes)) - macro_f1(y, pred[b], len(classes)), 4),
            "ci95_low": round(float(np.percentile(diffs, 2.5)), 4),
            "ci95_high": round(float(np.percentile(diffs, 97.5)), 4),
            "p_diff_le_0": round(float(np.mean(diffs <= 0)), 3),
            "different_predictions": int(np.sum(pred[a] != pred[b])),
        }
        out.append(row)
        print(f"{a:9s} - {b:13s}: {row['diff_macro_f1']:+.4f}  IC95 [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]  "
              f"predicciones distintas {row['different_predictions']}/{len(y)}")

    dest = args.predictions.parent / "paired_bootstrap.csv"
    with open(dest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("Guardado en", dest.relative_to(root) if dest.is_relative_to(root) else dest)


if __name__ == "__main__":
    main()
