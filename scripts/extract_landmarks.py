"""Extrae con MediaPipe Face Landmarker los puntos faciales y las blendshapes de los recortes.

Se ejecuta en la laptop (MediaPipe, CPU, ≈2 min); el HPC solo lee el resultado.
Usa app/services/face_mesh.py, la misma extracción y normalización que la app.

Entrada: data/classification/manifest.csv y los recortes de prepare_classification.py.
Por defecto procesa solo las imágenes revisadas por el autor (las que usa la MLP); con --all
procesa todos los recortes.

Para cada recorte guarda:
  * landmarks_raw   (478, 3): x, y normalizadas a la imagen [0, 1] y z relativa de MediaPipe
  * landmarks_norm  (478, 3): puntos normalizados (centro en la nariz, escala por la distancia
                              entre ojos, ojos horizontales); ver face_mesh.normalize_landmarks
  * blendshapes     (52,):    coeficientes de expresión en [0, 1]
  * found           bool:     False si MediaPipe no encontró la cara (matrices en 0)

Salidas:
  data/landmarks/landmarks.npz         matrices anteriores + crop (ruta relativa), en el mismo orden
  data/landmarks/landmarks_index.csv   una fila por recorte: crop, partición, etiqueta, found
  data/landmarks/landmarks_summary.json
  data/landmarks/blendshape_names.txt

Uso, desde la raíz del proyecto:
    python scripts/extract_landmarks.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite importar app/ desde scripts/

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.services.face_mesh import (  # noqa: E402
    DEFAULT_MODEL, EYE_LEFT_OUTER, EYE_RIGHT_OUTER, N_BLENDSHAPES, N_POINTS, NOSE_TIP,
    create_landmarker, detect_landmarks,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", type=Path, default=ROOT / "data/classification")
    ap.add_argument("--out", type=Path, default=ROOT / "data/landmarks")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--all", action="store_true", help="procesar todos los recortes, no solo los revisados")
    args = ap.parse_args()

    import mediapipe as mp

    rows = list(csv.DictReader((args.crops / "manifest.csv").open(encoding="utf-8")))
    if not args.all:
        rows = [r for r in rows if r["reviewed"] == "1"]
    n = len(rows)
    raw = np.zeros((n, N_POINTS, 3), np.float32)
    norm = np.zeros((n, N_POINTS, 3), np.float32)
    blend = np.zeros((n, N_BLENDSHAPES), np.float32)
    found = np.zeros(n, bool)
    names: list[str] = []
    with create_landmarker(args.model) as lm:
        for i, r in enumerate(rows):
            bgr = cv2.imread(str(args.crops / r["crop"]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise SystemExit(f"No se pudo leer {r['crop']}")
            res = detect_landmarks(lm, bgr)
            if res is not None:
                raw[i], norm[i], blend[i], found[i] = res["raw"], res["norm"], res["blendshapes"], True
                names = names or res["blendshape_names"]
            if i % 250 == 0:
                print(f"  {i}/{n}")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "landmarks.npz", crop=np.array([r["crop"] for r in rows]),
                        landmarks_raw=raw, landmarks_norm=norm, blendshapes=blend, found=found)
    with (args.out / "landmarks_index.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["row", "crop", "partition", "label", "reviewed", "photo", "group", "found"])
        for i, r in enumerate(rows):
            wr.writerow([i, r["crop"], r["partition"], r["label"], r["reviewed"], r["photo"], r["group"],
                         int(found[i])])
    (args.out / "blendshape_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    ok, tot = Counter(), Counter()
    for r, f in zip(rows, found):
        tot[r["partition"]] += 1
        ok[r["partition"]] += int(f)
    summary = dict(
        images=n, found=int(found.sum()), not_found=int((~found).sum()),
        by_partition={p: f"{ok[p]}/{tot[p]}" for p in tot},
        not_found_by_label=dict(Counter(f"{r['partition']}/{r['label']}" for r, f in zip(rows, found) if not f)),
        model=args.model.name, mediapipe_version=mp.__version__,
        normalization=dict(center=f"landmark {NOSE_TIP} (punta de la nariz)",
                           scale=f"distancia 2D entre landmarks {EYE_RIGHT_OUTER} y {EYE_LEFT_OUTER} "
                                 "(extremos externos de los ojos)",
                           rotation="ojos horizontales en el plano x-y"),
    )
    (args.out / "landmarks_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
