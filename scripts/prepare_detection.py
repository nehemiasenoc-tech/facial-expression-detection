"""Prepara el dataset de detección YOLO a partir de la exportación original.

- Lee data/raw/labelstudio_detection en SOLO LECTURA.
- Usa la división por grupos versionada en data/detection/detection_split.csv
  (generada por scripts/audit_detection.py) y comprueba que corresponda a la
  exportación actual: mismos archivos y mismo SHA-256.
- Excluye los duplicados exactos (action = descartar_duplicado_exacto).
- Convierte cada imagen al modo de color del detector (gray3 por defecto) con la
  función compartida app/services/preprocessing.py, la misma que usará la API.
- Regenera en data/detection/ solo lo que genera este script: images/, labels/, data.yaml,
  classes.txt, manifest.csv, dataset_summary.json y preprocessing.json. No toca la división
  (detection_split.*) ni otros archivos.

No entrena ningún modelo. Uso, desde la raíz del proyecto:
    python scripts/prepare_detection.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite importar app/ desde scripts/

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.services.preprocessing import (  # noqa: E402
    COLOR_MODES, apply_color_mode, limit_max_side, make_config, read_image_bgr, save_config,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PARTITIONS = ("train", "val", "test")
KNOWN_ACTIONS = {"usar", "descartar_duplicado_exacto", "revisar_archivo"}
# Lo único que este script borra dentro de --output antes de regenerar:
GENERATED = ("images", "labels", "data.yaml", "classes.txt", "manifest.csv", "dataset_summary.json", "preprocessing.json")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--raw", type=Path, default=None, help="Por defecto <raíz>/data/raw/labelstudio_detection")
    p.add_argument("--split", type=Path, default=None, help="Por defecto <raíz>/data/detection/detection_split.csv")
    p.add_argument("--output", type=Path, default=None, help="Por defecto <raíz>/data/detection")
    p.add_argument("--color-mode", choices=COLOR_MODES, default="gray3", help="Decidido: gray3")
    p.add_argument("--imgsz", type=int, default=640, help="Tamaño de entrada del detector (se registra)")
    p.add_argument("--max-side", type=int, default=1280,
                   help="Reduce imágenes con lado mayor > N (0 = no reducir). Solo almacenamiento/velocidad.")
    p.add_argument("--jpeg-quality", type=int, default=95)
    return p.parse_args()


def rel(path: Path, root: Path) -> str:
    try:
        return str(Path(os.path.abspath(path)).relative_to(Path(os.path.abspath(root))))
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------- validación
def audit_label(path: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        errors.append("etiqueta vacía")
    for number, row in enumerate(rows, start=1):
        if len(row) != 5:
            errors.append(f"línea {number}: se esperaban 5 campos")
            continue
        try:
            class_id = int(row[0])
            values = [float(value) for value in row[1:]]
        except ValueError:
            errors.append(f"línea {number}: valores no numéricos")
            continue
        if class_id != 0:
            errors.append(f"línea {number}: clase {class_id}; se esperaba 0")
        if any(value < 0 or value > 1 for value in values):
            errors.append(f"línea {number}: coordenada fuera de [0, 1]")
        if values[2] <= 0 or values[3] <= 0:
            errors.append(f"línea {number}: ancho o alto no positivos")
    return len(rows), errors


def load_split(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}. Ejecute primero: python scripts/audit_detection.py")
    with path.open(encoding="utf-8") as f:
        rows = {r["image"]: r for r in csv.DictReader(f)}
    for name, r in rows.items():
        if r["partition"] not in PARTITIONS:
            raise ValueError(f"{name}: partición inválida {r['partition']!r}")
        if r["action"] not in KNOWN_ACTIONS:
            raise ValueError(f"{name}: acción desconocida {r['action']!r}")
        if r["action"] == "revisar_archivo":
            raise ValueError(f"{name}: marcado como revisar_archivo; corrija el archivo y repita la auditoría")
        if r["action"] == "usar" and r["partition"] in {"val", "test"} and r["has_relatives"] == "True":
            raise ValueError(f"{name}: imagen con parientes en {r['partition']} (viola la política)")
    return rows


def check_against_raw(split: dict[str, dict], images: list[Path], labels: dict[str, Path]) -> None:
    names = {p.name for p in images}
    missing, extra = sorted(names - set(split)), sorted(set(split) - names)
    if missing or extra:
        raise ValueError("La división no corresponde a la exportación actual; vuelva a ejecutar "
                         f"audit_detection.py. Sin división: {missing[:5]} | Inexistentes: {extra[:5]}")
    orphan = sorted(set(labels) - {p.stem for p in images})
    if orphan:
        raise ValueError(f"Etiquetas sin imagen: {orphan[:5]}")
    changed = [p.name for p in images if sha256(p) != split[p.name]["sha256"]]
    if changed:
        raise ValueError(f"{len(changed)} imágenes cambiaron desde la auditoría (SHA-256 distinto), p. ej. "
                         f"{changed[:3]}. Vuelva a ejecutar audit_detection.py.")


# --------------------------------------------------------------------- principal
def main() -> None:
    args = parse_args()
    root = args.project_root
    raw = args.raw or root / "data" / "raw" / "labelstudio_detection"
    split_path = args.split or root / "data" / "detection" / "detection_split.csv"
    output = args.output or root / "data" / "detection"
    image_dir, label_dir = raw / "images", raw / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Faltan images/ o labels/ en {raw}")
    if Path(os.path.realpath(raw)) in Path(os.path.realpath(output)).parents or \
            os.path.realpath(raw) == os.path.realpath(output):
        raise SystemExit("La salida no puede estar dentro de la exportación original.")

    # 1. validar exportación + división
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    labels = {p.stem: p for p in label_dir.glob("*.txt")}
    split = load_split(split_path)
    check_against_raw(split, images, labels)
    for image in images:
        if image.stem not in labels:
            raise ValueError(f"No existe etiqueta para {image.name}")
        _, errors = audit_label(labels[image.stem])
        if errors:
            raise ValueError(f"{labels[image.stem].name}: {'; '.join(errors)}")

    # 2. construir en carpeta temporal (si algo falla, data/detection queda como estaba)
    tmp = output.parent / f".{output.name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    for kind in ("images", "labels"):
        for part in PARTITIONS:
            (tmp / kind / part).mkdir(parents=True)

    manifest, excluded = [], []
    for image in images:
        info = split[image.name]
        if info["action"] != "usar":
            excluded.append({"image": image.name, "action": info["action"], "exact_dup_of": info["exact_dup_of"]})
            continue
        part, label = info["partition"], labels[image.stem]
        bgr = read_image_bgr(image)
        orig_h, orig_w = bgr.shape[:2]
        out_img = apply_color_mode(limit_max_side(bgr, args.max_side), args.color_mode)
        out_path = tmp / "images" / part / f"{image.stem}.jpg"
        if not cv2.imwrite(str(out_path), out_img, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]):
            raise OSError(f"No se pudo escribir {out_path}")
        shutil.copyfile(label, tmp / "labels" / part / label.name)  # coordenadas normalizadas: no cambian
        n_boxes, _ = audit_label(label)
        manifest.append({
            "partition": part, "image": out_path.name, "label": label.name, "source_image": image.name,
            "source_sha256": info["sha256"], "output_sha256": sha256(out_path), "boxes": n_boxes,
            "group": info["group"], "has_relatives": info["has_relatives"], "label_review": info["label_review"],
            "orig_w": orig_w, "orig_h": orig_h, "out_w": out_img.shape[1], "out_h": out_img.shape[0],
        })

    # 3. metadatos
    (tmp / "data.yaml").write_text(
        "# Sin \"path\": Ultralytics toma como raíz la carpeta de este archivo,\n"
        "# sin importar desde dónde se ejecute el entrenamiento (Fedora o HPC).\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: face\n",
        encoding="utf-8",
    )
    (tmp / "classes.txt").write_text("face\n", encoding="utf-8")
    with (tmp / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(sorted(manifest, key=lambda r: (PARTITIONS.index(r["partition"]), r["image"])))
    save_config(make_config("detector", args.color_mode, args.imgsz), tmp)

    images_per = Counter(r["partition"] for r in manifest)
    boxes_per = Counter()
    for r in manifest:
        boxes_per[r["partition"]] += r["boxes"]
    summary = {
        "created": date.today().isoformat(),
        "source": rel(raw, root),
        "split_file": rel(split_path, root),
        "split_sha256": sha256(split_path),
        "color_mode": args.color_mode,
        "max_side": args.max_side,
        "jpeg_quality": args.jpeg_quality,
        "images": sum(images_per.values()),
        "boxes": sum(boxes_per.values()),
        "split": {p: images_per[p] for p in PARTITIONS},
        "boxes_per_split": {p: boxes_per[p] for p in PARTITIONS},
        "excluded": excluded,
        "label_review": [r["source_image"] for r in manifest if r["label_review"]],
        "classes": {"0": "face"},
        "versions": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__},
    }
    (tmp / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")

    # 4. reemplazar SOLO lo generado por este script (se conservan .gitkeep y otros archivos)
    output.mkdir(parents=True, exist_ok=True)
    for name in GENERATED:
        target = output / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        shutil.move(str(tmp / name), str(target))
    shutil.rmtree(tmp)

    print("Dataset preparado:", output)
    print(f"Imágenes: {summary['images']} | Cajas: {summary['boxes']} | "
          f"División: {'/'.join(str(images_per[p]) for p in PARTITIONS)} | Color: {args.color_mode}")
    print(f"Excluidas: {len(excluded)} (duplicados exactos)")
    if summary["label_review"]:
        print("Etiquetas a revisar:", ", ".join(summary["label_review"]))


if __name__ == "__main__":
    main()
