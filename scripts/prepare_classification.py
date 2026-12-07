"""Recorta los rostros para la clasificación (CNN y MediaPipe/MLP) según la división auditada.

Lee data/classification/classification_split.csv (generado por audit_classification.py) y, para
cada imagen con action == "usar":
  1. abre la imagen ORIGINAL a color desde su fuente (--archive o --reviewed);
  2. aplica app/services/preprocessing.crop_face_yolo(): cuadrado centrado en la caja del rostro,
     margen 0.15, borde replicado si se sale de la imagen, 224 x 224 px. Sin caja (JAFFE y otras
     revisadas que no están en archive): imagen completa llevada a cuadrado;
  3. guarda el recorte en data/classification/<partición>/<clase>/.
La app aplica la misma función a las cajas que devuelve YOLO (crop_face_xyxy).

El margen 0.15 + borde replicado salió de scripts/check_mediapipe_margin.py (6 dic 2026):
MediaPipe encontró la cara en el 98,4 % de las imágenes revisadas, frente a 96,3 % con la
imagen completa y 93,2 % sin margen.

Salidas (solo se reemplaza lo que genera este script; la división no se toca):
  data/classification/{train,val,test}/<clase>/<foto>_<sha>.jpg
  data/classification/manifest.csv
  data/classification/preprocessing.json
  data/classification/dataset_summary.json

Uso, desde la raíz del proyecto (rutas de ejemplo de la laptop del autor):
    python scripts/prepare_classification.py \\
        --archive "../DetectionEmotions_Plantilla/Code/Data/Recolectada/archive/8 Facial Expressions you need" \\
        --reviewed ../DetectionEmotions_Plantilla/Code/Data/Clean/Masck_separated
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite importar app/ desde scripts/

import cv2  # noqa: E402

from app.services.preprocessing import CROP_MARGIN, CROP_SIZE, crop_face_yolo  # noqa: E402

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
PARTS = ("train", "val", "test")
GENERATED = (*PARTS, "manifest.csv", "preprocessing.json", "dataset_summary.json")


def work(job: tuple) -> dict:
    src, box_txt, out_path, margin, size, quality = job
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        return {"error": f"no se pudo leer {src}"}
    box = tuple(map(float, box_txt.split())) if box_txt else None
    crop, padded = crop_face_yolo(img, box, margin, size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        return {"error": f"no se pudo escribir {out_path}"}
    h, w = img.shape[:2]
    side = max(h, w) if box is None else round(max(box[2] * w, box[3] * h))
    return {"crop_side_px": int(side), "padded": int(padded)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--reviewed", type=Path, required=True)
    ap.add_argument("--margin", type=float, default=CROP_MARGIN)
    ap.add_argument("--size", type=int, default=CROP_SIZE)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "data/classification")
    args = ap.parse_args()

    split_csv = ROOT / "data/classification/classification_split.csv"
    if not split_csv.is_file():
        raise SystemExit(f"No existe {split_csv}. Ejecute primero scripts/audit_classification.py")
    rows = [r for r in csv.DictReader(split_csv.open(encoding="utf-8")) if r["action"] == "usar"]

    tmp = args.out / ".tmp_crops"
    if tmp.exists():
        shutil.rmtree(tmp)
    jobs, manifest = [], []
    for r in rows:
        src = (args.archive if r["source"] == "archive" else args.reviewed) / r["image"]
        rel = Path(r["partition"]) / r["label_final"] / f"{r['photo']}_{r['sha256'][:12]}.jpg"
        jobs.append((src, r["box"], tmp / rel, args.margin, args.size, args.quality))
        manifest.append(dict(crop=rel.as_posix(), source=r["source"], image=r["image"],
                             partition=r["partition"], label=r["label_final"], label_source=r["label_source"],
                             reviewed=int(bool(r["label_user"])), photo=r["photo"], group=r["group"],
                             sha256=r["sha256"], box=r["box"]))
    errors = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (m, res) in enumerate(zip(manifest, ex.map(work, jobs, chunksize=64))):
            if "error" in res:
                errors.append(res["error"])
            m.update(res)
            if k % 10000 == 0:
                print(f"  {k}/{len(jobs)}")
    if errors:
        shutil.rmtree(tmp)
        raise SystemExit(f"{len(errors)} errores; no se modificó data/classification. Ej.: {errors[:3]}")

    cols = ["crop", "source", "image", "partition", "label", "label_source", "reviewed", "photo", "group",
            "sha256", "box", "crop_side_px", "padded"]
    with (tmp / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(manifest)
    prep = dict(
        version=1, model="clasificación (CNN y MediaPipe Face Landmarker -> MLP)", classes=CLASSES,
        source_color="BGR original (se recorta antes de cualquier conversión de color)",
        crop=dict(function="app/services/preprocessing.py: crop_face_yolo / crop_face_xyxy",
                  shape="cuadrado centrado en la caja del rostro", margin=args.margin,
                  side="max(ancho_caja, alto_caja) * (1 + 2 * margin)",
                  outside_image="cv2.copyMakeBorder BORDER_REPLICATE",
                  no_box="imagen completa llevada a cuadrado con BORDER_REPLICATE, sin margen"),
        resize=dict(size=args.size, interpolation="INTER_AREA al reducir, INTER_CUBIC al ampliar"),
        storage=dict(format="jpg", quality=args.quality),
    )
    (tmp / "preprocessing.json").write_text(json.dumps(prep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cnt = Counter((m["partition"], m["label"]) for m in manifest)
    rev = Counter((m["partition"], m["label"]) for m in manifest if m["reviewed"])
    summary = dict(
        images=len(manifest),
        all={p: {c: cnt[(p, c)] for c in CLASSES} for p in PARTS},
        reviewed_only={p: {c: rev[(p, c)] for c in CLASSES} for p in PARTS},
        padded=sum(m["padded"] for m in manifest),
        upscaled_below_size=sum(m["crop_side_px"] < args.size for m in manifest),
    )
    (tmp / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")
    for name in GENERATED:  # reemplazar solo lo generado por este script
        target = args.out / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        if (tmp / name).exists():
            shutil.move(str(tmp / name), str(target))
    shutil.rmtree(tmp)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
