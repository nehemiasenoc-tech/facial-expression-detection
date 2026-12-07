"""Prueba de margen del recorte para MediaPipe Face Landmarker (solo lectura).

Para cada imagen revisada por el autor (las que usará la MLP) se prueba:
  * imagen completa (referencia)
  * recorte cuadrado centrado en la caja del rostro, lado = max(ancho, alto) * (1 + 2 * margen)
      - "clip": si el cuadrado se sale de la imagen, se recorta hasta el borde
      - "pad":  si se sale, se completa con un borde artificial (replicando los píxeles del borde)
y se registra si MediaPipe encuentra la cara.

Imágenes sin caja (JAFFE y otras) usan la imagen completa como caja.
Resultado (6 dic 2026): margen 0.15 + borde replicado (98,4 %) -> decidido en
app/services/preprocessing.py (CROP_MARGIN). Requiere MediaPipe (requirements-app.txt).
Salidas: results/classification/data_audit/mediapipe_margin.{csv,json}

Uso, desde la raíz del proyecto (rutas de ejemplo de la laptop del autor):
    python scripts/check_mediapipe_margin.py \
        --archive "../DetectionEmotions_Plantilla/Code/Data/Recolectada/archive/8 Facial Expressions you need" \
        --reviewed ../DetectionEmotions_Plantilla/Code/Data/Clean/Masck_separated
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite importar app/ desde scripts/

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.services.face_mesh import DEFAULT_MODEL, create_landmarker, detect_landmarks  # noqa: E402

MARGINS = [0.0, 0.15, 0.25, 0.40]
MODES = ["clip", "pad"]


def square_crop(img: np.ndarray, box: tuple[float, float, float, float], margin: float, mode: str) -> np.ndarray:
    H, W = img.shape[:2]
    cx, cy, bw, bh = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    side = max(bw, bh) * (1 + 2 * margin)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    if mode == "clip":
        return img[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    pad = (max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W))
    if any(pad):
        img = cv2.copyMakeBorder(img, *pad, cv2.BORDER_REPLICATE)
        x0, x1, y0, y1 = x0 + pad[2], x1 + pad[2], y0 + pad[0], y1 + pad[0]
    return img[y0:y1, x0:x1]


def category(box: str) -> str:
    if not box:
        return "sin_caja"
    _, _, w, h = map(float, box.split())
    a = w * h
    return "caja_>=80%" if a >= 0.8 else "caja_50-80%" if a >= 0.5 else "caja_<50%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--reviewed", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader((ROOT / "data/classification/classification_split.csv").open(encoding="utf-8"))
            if r["label_user"] and r["action"] == "usar"]
    configs = [("completa", None)] + [(m, mm) for m in MODES for mm in MARGINS]
    out_rows, ok = [], defaultdict(lambda: defaultdict(int))
    tot = defaultdict(int)
    with create_landmarker(args.model) as lm:
        for k, r in enumerate(rows):
            src = (args.archive if r["source"] == "archive" else args.reviewed) / r["image"]
            img = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if img is None:
                continue
            box = tuple(map(float, r["box"].split())) if r["box"] else (0.5, 0.5, 1.0, 1.0)
            cat = category(r["box"])
            res = dict(image=r["image"], label=r["label_final"], partition=r["partition"], categoria=cat)
            for mode, margin in configs:
                crop = img if mode == "completa" else square_crop(img, box, margin, mode)
                found = detect_landmarks(lm, np.ascontiguousarray(crop)) is not None
                name = mode if margin is None else f"{mode}_{int(margin * 100)}"
                res[name] = int(found)
                for c in (cat, "TOTAL"):
                    ok[name][c] += found
            for c in (cat, "TOTAL"):
                tot[c] += 1
            out_rows.append(res)
            if k % 200 == 0:
                print(f"  {k}/{len(rows)}")
    out = ROOT / "results/classification/data_audit"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "mediapipe_margin.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        wr.writeheader()
        wr.writerows(out_rows)
    summary = {name: {c: f"{ok[name][c]}/{tot[c]} ({100 * ok[name][c] / tot[c]:.1f}%)" for c in tot}
               for name in ok}
    (out / "mediapipe_margin.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    cats = ["TOTAL", "caja_<50%", "caja_50-80%", "caja_>=80%", "sin_caja"]
    print(f"\n{'config':12s}" + "".join(f"{c:>18s}" for c in cats))
    print(f"{'(n)':12s}" + "".join(f"{tot[c]:>18d}" for c in cats))
    for name in ok:
        print(f"{name:12s}" + "".join(f"{100 * ok[name][c] / tot[c]:>17.1f}%" for c in cats))


if __name__ == "__main__":
    main()
