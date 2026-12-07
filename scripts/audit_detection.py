#!/usr/bin/env python3
"""Auditoría de duplicados y división por grupos del dataset de detección facial.

Garantías:
- Lee data/raw/labelstudio_detection SOLO EN MODO LECTURA.
- Escribe el reporte completo y la división propuesta en results/detection/data_audit/.
  La división congelada (versionada en Git) es data/detection/detection_split.csv; solo se
  reemplaza si se pasa --split-out con esa ruta (ver DEFAULT_SPLIT).
- Lee las decisiones manuales opcionales de data/detection/review_decisions.csv y
  data/detection/series_decisions.csv (no se usaron: la división actual es automática).
- No mueve, borra ni modifica ninguna imagen o etiqueta.

Política (decidida el 04/12/2026):
- solo se eliminan los duplicados exactos;
- toda imagen con algún pariente (variante, sesión o por confirmar) va a train;
- val/test (10 % + 10 %) solo con imágenes sin parientes.

Etapas:
  1. Inventario: SHA-256, dimensiones, EXIF, pHash, cajas.
  2. Filtro barato sobre todos los pares -> pares sospechosos.
  3. Verificación ORB + RANSAC solo sobre los sospechosos.
  4. Grupos (union-find) con relaciones "variante" y "sesion".
  5. División 80/10/10 por grupos, estratificada por nº de rostros.
  6. Reportes CSV/JSON y página review.html para revisión visual.
Requisitos: Python 3.12, Pillow, NumPy, opencv-python-headless.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import random
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LS_PREFIX = re.compile(r"^[0-9a-f]{8}-")          # prefijo que añade Label Studio
RF_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$")         # sufijo de exportación Roboflow
EXT_SUFFIX = re.compile(r"_(jpe?g|png|webp|bmp|jfif)$", re.IGNORECASE)
GENERIC_CORE = re.compile(r"(\d{1,4}|(img|image|images|foto|descarga|download)[\s_\-()\d]*)", re.IGNORECASE)
CAMERA_SEQ = re.compile(r"^(IMG|DSC|DSCN|PXL|DCIM)_?(\d{3,6})$", re.IGNORECASE)   # IMG_1650
CAMERA_DATE = re.compile(r"^(\d{8})_(\d{6})$")                                       # 20231116_011446

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "raw" / "labelstudio_detection"
DEFAULT_OUTPUT = ROOT / "results" / "detection" / "data_audit"
DEFAULT_REVIEW = ROOT / "data" / "detection"
# La división CONGELADA (con la que se entrenó y evaluó el detector) es data/detection/detection_split.csv.
# Por defecto este script NO la sobrescribe: escribe la propuesta en el reporte. Volver a correrlo no
# reproduce exactamente la división congelada, porque el 05/12/2026 se corrigió una etiqueta y el
# número de cajas por imagen se usa para estratificar. Para reemplazarla a propósito:
#     python scripts/audit_detection.py --split-out data/detection/detection_split.csv
DEFAULT_SPLIT = DEFAULT_OUTPUT / "proposed_detection_split.csv"

VARIANT, SESSION = "variante", "sesion"


# ---------------------------------------------------------------- argumentos
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Carpeta con images/ y labels/")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Reporte completo (no versionado)")
    p.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW,
                   help="Carpeta con review_decisions.csv y series_decisions.csv (opcionales, versionados)")
    p.add_argument("--split-out", type=Path, default=DEFAULT_SPLIT, help="CSV de división versionado")
    p.add_argument("--current-manifest", type=Path, default=None,
                   help="Opcional: manifest.csv de una división anterior, para medir su fuga")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--phash-strong", type=int, default=6, help="pHash <= N: mismo contenido sin más pruebas")
    p.add_argument("--phash-suspect", type=int, default=20, help="pHash <= N: par sospechoso, verificar con ORB")
    p.add_argument("--phash-variant", type=int, default=4,
                   help="Con ORB confirmado y pHash <= N el par se trata como la misma foto (variante)")
    p.add_argument("--orb-same", type=int, default=25, help="Inliers ORB >= N: mismo contenido")
    p.add_argument("--orb-review", type=int, default=10, help="Inliers ORB >= N: revisión visual")
    p.add_argument("--camera-window", type=int, default=50, help="IMG_1640 vs IMG_1690: posible misma sesión")
    p.add_argument("--min-iou", type=float, default=0.8, help="IoU mínimo para considerar consistentes dos etiquetas")
    p.add_argument("--imgsz", type=int, default=640, help="Tamaño de entrada YOLO para estimar el rostro en píxeles")
    p.add_argument("--small-face", type=float, default=16.0, help="Rostro menor a N px tras redimensionar: marcar")
    p.add_argument("--no-sheets", action="store_true", help="No generar hojas de contacto PNG ni review.html")
    return p.parse_args()


# ---------------------------------------------------------------- utilidades
def _rel(path: Path) -> str:
    """Ruta relativa a la raíz del proyecto si es posible (evita rutas absolutas de una máquina)."""
    try:  # sin resolver enlaces simbólicos: se conserva la ruta lógica del proyecto
        return str(Path(os.path.abspath(path)).relative_to(ROOT))
    except ValueError:
        return str(path)


def origin_of(stem: str) -> str:
    """'4f4e0ad8-IMG_2495_jpg.rf.abc' -> 'IMG_2495_jpg' (nombre de la foto original)."""
    return RF_SUFFIX.sub("", LS_PREFIX.sub("", stem))


def is_generic(origin: str) -> bool:
    """Nombres como '1_jpg' o 'images (3)_jpeg' no identifican una foto concreta."""
    return bool(GENERIC_CORE.fullmatch(EXT_SUFFIX.sub("", origin)))


def camera_key(origin: str) -> tuple[str, int] | None:
    core = EXT_SUFFIX.sub("", origin)
    if m := CAMERA_SEQ.match(core):
        return m.group(1).upper(), int(m.group(2))
    if m := CAMERA_DATE.match(core):
        return m.group(1), 0  # misma fecha -> misma ventana
    return None


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m


DCT32 = _dct_matrix(32)


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def phash(gray: Image.Image) -> int:
    """Hash perceptual de 64 bits (DCT de 32x32, frecuencias bajas 8x8)."""
    a = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (DCT32 @ a @ DCT32.T)[:8, :8]
    return _bits_to_int((low > np.median(low)).ravel())


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax0, ay0, ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx0, by0, bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / union if union > 0 else 0.0


def labels_consistent(a: list, b: list, min_iou: float) -> tuple[bool, float]:
    """Mismo nº de cajas y cada caja con pareja de IoU >= min_iou."""
    if len(a) != len(b):
        return False, 0.0
    worst = min((max((iou(x, y) for y in b), default=0.0) for x in a), default=1.0)
    return worst >= min_iou, round(worst, 3)


def read_label(path: Path) -> tuple[list[tuple[float, ...]], str | None]:
    if not path.is_file():
        return [], "sin etiqueta"
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            return boxes, "línea con campos != 5"
        boxes.append(tuple(float(x) for x in parts))
    return boxes, None


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- 1. inventario
def build_inventory(source: Path, imgsz: int, small_face: float) -> list[dict]:
    image_dir, label_dir = source / "images", source / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Faltan images/ o labels/ en {source}")
    records = []
    for img in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        origin = origin_of(img.stem)
        data = img.read_bytes()
        boxes, label_error = read_label(label_dir / f"{img.stem}.txt")
        rec: dict = {
            "image": img.name, "path": str(img), "origin": origin, "generic_name": is_generic(origin),
            "camera": camera_key(origin), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "boxes": boxes, "n_boxes": len(boxes), "label_error": label_error or "", "error": "",
        }
        try:
            with Image.open(img) as im:
                im.verify()
            with Image.open(img) as im:
                rec["format"] = im.format
                rec["raw_w"], rec["raw_h"] = im.size
                rec["exif_orientation"] = im.getexif().get(0x0112, 1)
                view = ImageOps.exif_transpose(im)  # orientación que muestra el navegador
                rec["w"], rec["h"] = view.size
                rec["grayscale"] = view.mode in {"L", "LA"} or _is_gray(view)
                gray = view.convert("L")
                rec["phash"] = phash(gray)
                rec["phash_flip"] = phash(ImageOps.mirror(gray))
        except Exception as exc:  # imagen dañada o ilegible
            rec["error"] = f"{type(exc).__name__}: {exc}"
            records.append(rec)
            continue
        scale = imgsz / max(rec["w"], rec["h"])
        sizes = [min(b[3] * rec["w"], b[4] * rec["h"]) * scale for b in boxes]
        rec["min_face_px"] = round(min(sizes), 1) if sizes else ""
        rec["small_face"] = bool(sizes) and min(sizes) < small_face
        records.append(rec)
    return records


def _is_gray(img: Image.Image) -> bool:
    """True si una imagen RGB tiene los tres canales prácticamente iguales."""
    a = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.int16)
    return int(np.abs(a[..., 0] - a[..., 1]).max()) <= 8 and int(np.abs(a[..., 1] - a[..., 2]).max()) <= 8


# ---------------------------------------------------------------- 2-3. pares
class OrbMatcher:
    """Cuenta correspondencias ORB geométricamente consistentes (RANSAC, similitud 2D).
    Robusto a rotación, escala, recorte, escala de grises y contraste."""

    def __init__(self, side: int = 512, features: int = 1500):
        self.side, self.orb, self.cache = side, cv2.ORB_create(features), {}
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _features(self, path: str):
        if path not in self.cache:
            im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            s = self.side / max(im.shape)
            im = cv2.equalizeHist(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
            self.cache[path] = self.orb.detectAndCompute(im, None)
        return self.cache[path]

    def inliers(self, path_a: str, path_b: str) -> int:
        (ka, da), (kb, db) = self._features(path_a), self._features(path_b)
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            return 0
        good = [m[0] for m in self.bf.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 8:
            return 0
        pa = np.float32([ka[g.queryIdx].pt for g in good])
        pb = np.float32([kb[g.trainIdx].pt for g in good])
        _, mask = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=5)
        return int(mask.sum()) if mask is not None else 0


def find_pairs(recs: list[dict], args) -> tuple[list[dict], list[dict]]:
    """Devuelve (enlaces automáticos, candidatos a revisión visual).
    Cada enlace lleva 'kind': variante (misma foto) o sesion (misma escena/persona, foto distinta)."""
    valid = [r for r in recs if not r["error"]]
    orb = OrbMatcher()
    auto, review = [], []
    for i, a in enumerate(valid):
        for b in valid[i + 1:]:
            d_p = min(hamming(a["phash"], b["phash"]), hamming(a["phash"], b["phash_flip"]))
            exact = a["sha256"] == b["sha256"]
            same_origin = a["origin"] == b["origin"]
            row = {"image_a": a["image"], "image_b": b["image"], "phash_dist": d_p,
                   "same_origin": same_origin, "orb_inliers": ""}

            # -- reglas sin ORB
            if exact:
                auto.append({**row, "kind": VARIANT, "reasons": "exacto"})
                continue
            if same_origin and not a["generic_name"]:
                auto.append({**row, "kind": VARIANT, "reasons": "mismo_origen"})
                continue
            suspect = same_origin or d_p <= args.phash_suspect
            if not suspect:
                continue

            # -- verificación ORB solo para sospechosos
            n = orb.inliers(a["path"], b["path"])
            row["orb_inliers"] = n
            if n >= args.orb_same or d_p <= args.phash_strong:
                # misma foto si comparte nombre o si la imagen completa es casi idéntica; si no, misma sesión
                kind = VARIANT if same_origin or (n >= args.orb_same and d_p <= args.phash_variant) else SESSION
                reason = "nombre_generico+orb" if same_origin else ("orb" if n >= args.orb_same else "phash")
                auto.append({**row, "kind": kind, "reasons": reason})
            elif n >= args.orb_review:
                review.append({**row, "kind": "", "reasons": "orb_intermedio" + ("+nombre_generico" if same_origin else "")})
    return auto, review


def camera_series(recs: list[dict], window: int) -> list[dict]:
    """Agrupa nombres de cámara consecutivos (IMG_1640, IMG_1644, ...) en series.
    Una serie con >= 2 fotos distintas es probablemente una misma sesión fotográfica."""
    by_prefix = defaultdict(list)
    for r in recs:
        if r["camera"] and not r["error"]:
            by_prefix[r["camera"][0]].append(r)
    series = []
    for prefix, items in sorted(by_prefix.items()):
        items.sort(key=lambda r: (r["camera"][1], r["image"]))
        chain = [items[0]]
        for r in items[1:]:
            if r["camera"][1] - chain[-1]["camera"][1] <= window:
                chain.append(r)
            else:
                series.append(chain)
                chain = [r]
        series.append(chain)
    out = []
    for chain in series:
        if len({r["origin"] for r in chain}) < 2:
            continue
        lo, hi = chain[0]["camera"][1], chain[-1]["camera"][1]
        out.append({"series": f"{chain[0]['camera'][0]}_{lo}-{hi}", "n_images": len(chain),
                    "images": [r["image"] for r in chain]})
    return out


def load_series_decisions(path: Path) -> dict[str, str]:
    """Columna decision: sesion (por defecto) | distinto."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        return {r["series"]: (r.get("decision") or "").strip().lower() for r in csv.DictReader(f)}


def series_links(series: list[dict], decisions: dict[str, str]) -> list[dict]:
    links = []
    for s in series:
        if decisions.get(s["series"]) == "distinto":
            continue
        for a, b in zip(s["images"], s["images"][1:]):
            links.append({"image_a": a, "image_b": b, "kind": SESSION, "reasons": f"serie_camara:{s['series']}",
                          "phash_dist": "", "orb_inliers": "", "same_origin": False})
    return links


def load_decisions(path: Path | None) -> dict[frozenset, str]:
    """Valores aceptados en la columna decision: mismo | sesion | distinto."""
    if path is None or not path.is_file():
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            decision = (row.get("decision") or "").strip().lower()
            if decision in {"mismo", "sesion", "distinto"}:
                out[frozenset((row["image_a"], row["image_b"]))] = decision
    return out


# ---------------------------------------------------------------- 4. grupos
class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def clusters(self) -> list[list[str]]:
        members = defaultdict(list)
        for x in self.parent:
            members[self.find(x)].append(x)
        return sorted((sorted(m) for m in members.values()), key=lambda m: m[0])


def effective_links(auto, review, decisions) -> list[dict]:
    """Aplica la revisión visual. Política conservadora ("ante la duda, se agrupa"):
    - 'distinto' anula el enlace (salvo duplicados exactos, que no se pueden anular);
    - 'mismo' / 'sesion' fijan el tipo de relación;
    - un candidato SIN decisión también se agrupa (tipo 'por_confirmar'), así nunca
      termina una posible copia en val/test. Revisar solo sirve para liberar imágenes."""
    links = []
    for e in auto:
        d = decisions.get(frozenset((e["image_a"], e["image_b"])))
        if e["reasons"] == "exacto" or d is None:
            links.append(e)
        elif d in {"mismo", "sesion"}:
            links.append({**e, "kind": VARIANT if d == "mismo" else SESSION, "reasons": e["reasons"] + "+revisado"})
    for e in review:
        d = decisions.get(frozenset((e["image_a"], e["image_b"])))
        if d == "distinto":
            continue
        kind = VARIANT if d == "mismo" else SESSION if d == "sesion" else "por_confirmar"
        links.append({**e, "kind": kind, "reasons": e["reasons"] + ("+revisado" if d else "")})
    return links


# ---------------------------------------------------------------- 5. política y división
def assign(recs_by_name, links, ratios, seed, min_iou):
    groups_uf = UnionFind(recs_by_name)
    variants_uf = UnionFind(recs_by_name)
    for e in links:
        groups_uf.union(e["image_a"], e["image_b"])
        if e["kind"] == VARIANT:
            variants_uf.union(e["image_a"], e["image_b"])
    groups = {f"G{k:03d}": m for k, m in enumerate(groups_uf.clusters(), start=1)}
    group_of = {n: g for g, ms in groups.items() for n in ms}
    variant_of = {n: f"V{k:03d}" for k, ms in enumerate(variants_uf.clusters(), start=1) for n in ms}

    # 5a. duplicados exactos: conservar uno, comprobar consistencia de etiquetas
    plan: dict[str, dict] = {n: {"group": group_of[n], "variant_cluster": variant_of[n], "exact_dup_of": "",
                                 "label_review": ""} for n in recs_by_name}
    by_sha = defaultdict(list)
    for n, r in recs_by_name.items():
        by_sha[r["sha256"]].append(n)
    for same in by_sha.values():
        if len(same) < 2:
            continue
        same.sort(key=lambda n: (-recs_by_name[n]["n_boxes"], n))
        keep = same[0]
        for n in same[1:]:
            plan[n]["exact_dup_of"] = keep
            ok, worst = labels_consistent(recs_by_name[keep]["boxes"], recs_by_name[n]["boxes"], min_iou)
            if not ok:
                plan[keep]["label_review"] = f"anotación doble inconsistente (IoU mín {worst}) con {n}"

    # 5b. política acordada (04/12/2026):
    #     - solo se eliminan duplicados exactos;
    #     - toda imagen que tenga algún pariente (variante, sesión o por confirmar) va a TRAIN;
    #     - val y test se llenan SOLO con imágenes sin parientes, hasta el 10 % de las usables.
    #     El tamaño del grupo se cuenta después de quitar los exactos: si solo quedaba una copia,
    #     esa imagen ya no tiene parientes y puede ir a val/test.
    alive = {g: [n for n in names if not plan[n]["exact_dup_of"]] for g, names in groups.items()}
    usable = {n for n in plan if not plan[n]["exact_dup_of"]
              and not recs_by_name[n]["error"] and not recs_by_name[n]["label_error"]}
    singles = [g for g, names in alive.items() if len(names) == 1 and names[0] in usable]

    def stratum(names):
        return "varios_rostros" if any(recs_by_name[n]["n_boxes"] > 1 for n in names) else "un_rostro"

    usable_per_stratum = Counter(stratum([n]) for n in usable)
    pool = defaultdict(list)
    for g in singles:
        pool[stratum(alive[g])].append(g)

    rng = random.Random(seed)
    split: dict[str, str] = {g: "train" for g in groups}
    for key in sorted(pool):
        gids = sorted(pool[key])
        rng.shuffle(gids)
        n_test = round(usable_per_stratum[key] * ratios[2])
        n_val = round(usable_per_stratum[key] * ratios[1])
        for k, g in enumerate(gids[:n_test + n_val]):
            split[g] = "test" if k < n_test else "val"

    # 5c. acción final por imagen
    for name, p in plan.items():
        rec = recs_by_name[name]
        p["partition"] = split[p["group"]]
        p["has_relatives"] = len(alive[p["group"]]) > 1
        if rec["error"] or rec["label_error"]:
            p["action"] = "revisar_archivo"
        elif p["exact_dup_of"]:
            p["action"] = "descartar_duplicado_exacto"
        else:
            p["action"] = "usar"
    return groups, split, plan


# ---------------------------------------------------------------- 6. fuga actual
def current_leakage(manifest: Path, groups) -> tuple[list[dict], dict[str, str]]:
    if not manifest.is_file():
        return [], {}
    with manifest.open(encoding="utf-8") as f:
        current = {r["image"]: r["partition"] for r in csv.DictReader(f)}
    rows = []
    for gid, names in groups.items():
        parts = sorted({current.get(n, "?") for n in names})
        if len(names) > 1 and len(parts) > 1:
            rows.append({"group": gid, "n_images": len(names), "partitions": "+".join(parts),
                         "images": " ; ".join(f"{n} [{current.get(n, '?')}]" for n in names)})
    return rows, current


# ---------------------------------------------------------------- 7. revisión visual
def _thumb(rec: dict, caption: str, height: int = 200) -> Image.Image:
    font = ImageFont.load_default()
    with Image.open(rec["path"]) as im:
        view = ImageOps.exif_transpose(im).convert("RGB")
    w, h = view.size
    draw = ImageDraw.Draw(view)
    for _, xc, yc, bw, bh in rec["boxes"]:
        x0, y0 = (xc - bw / 2) * w, (yc - bh / 2) * h
        draw.rectangle([x0, y0, x0 + bw * w, y0 + bh * h], outline=(255, 0, 0), width=max(2, w // 200))
    view.thumbnail((10_000, height))
    canvas = Image.new("RGB", (max(view.width, 230), view.height + 32), "white")
    canvas.paste(view, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((3, view.height + 2), rec["image"][:38], fill="black", font=font)
    d.text((3, view.height + 16), caption, fill="black", font=font)
    return canvas


def _sheet(tiles: list[Image.Image], path: Path, per_row: int = 5) -> None:
    rows = [tiles[i:i + per_row] for i in range(0, len(tiles), per_row)]
    width = max(sum(t.width + 8 for t in row) for row in rows)
    heights = [max(t.height for t in row) for row in rows]
    sheet = Image.new("RGB", (width, sum(heights) + 8 * len(rows)), "white")
    y = 0
    for row, h in zip(rows, heights):
        x = 0
        for t in row:
            sheet.paste(t, (x, y))
            x += t.width + 8
        y += h + 8
    sheet.save(path)


def make_review(out: Path, recs_by_name, groups, plan, review, current, series) -> None:
    rdir = out / "review"
    rdir.mkdir(exist_ok=True)
    for old in rdir.glob("*.png"):
        old.unlink()  # solo borra PNG generados por este mismo script dentro de output/review
    parts = ["<html><head><meta charset='utf-8'><title>Revisión de duplicados</title>",
             "<style>body{font-family:sans-serif;margin:20px}img{max-width:100%;border:1px solid #ccc}"
             "h3{margin-top:28px}</style></head><body>",
             "<h1>Revisión visual de duplicados (borrador)</h1>",
             "<p>Cajas rojas = etiquetas YOLO. Texto bajo cada imagen: [partición actual] → partición "
             "propuesta / acción. Regla: toda imagen con parientes va a train; val/test solo reciben imágenes "
             "sin parientes. Los candidatos SIN decisión se agrupan (van a train). Si un par NO está "
             "relacionado, anote <b>distinto</b> en data/detection/review_decisions.csv (copia de "
             "review_decisions_template.csv) para liberarlo; también puede anotar <b>mismo</b> o <b>sesion</b>.</p>",
             "<h2>1. Candidatos para revisión</h2>"]
    for k, c in enumerate(review, start=1):
        cid = f"C{k:03d}"
        tiles = [_thumb(recs_by_name[c[x]], f"[{current.get(c[x], '?')}]") for x in ("image_a", "image_b")]
        _sheet(tiles, rdir / f"{cid}.png")
        parts.append(f"<h3>{cid} · {html.escape(c['reasons'])} · pHash={c['phash_dist']} · "
                     f"ORB={c['orb_inliers']}</h3><img src='review/{cid}.png'>")
    parts.append("<h2>2. Series de cámara (por defecto: misma sesión). Si no lo son, anote <b>distinto</b> "
                 "en data/detection/series_decisions.csv</h2>")
    for s in series:
        tiles = [_thumb(recs_by_name[n], f"[{current.get(n, '?')}]", height=150) for n in s["images"]]
        _sheet(tiles, rdir / f"S_{s['series']}.png")
        parts.append(f"<h3>{s['series']} ({s['n_images']} imágenes)</h3><img src='review/S_{s['series']}.png'>")
    parts.append("<h2>3. Grupos formados automáticamente (más de una imagen)</h2>")
    for gid, names in groups.items():
        if len(names) < 2:
            continue
        tiles = [_thumb(recs_by_name[n], f"[{current.get(n, '?')}] -> {plan[n]['partition']} / {plan[n]['action']}")
                 for n in names]
        _sheet(tiles, rdir / f"{gid}.png")
        parts.append(f"<h3>{gid} ({len(names)} imágenes)</h3><img src='review/{gid}.png'>")
    parts.append("</body></html>")
    (out / "review.html").write_text("\n".join(parts), encoding="utf-8")


# ---------------------------------------------------------------- principal
def main() -> None:
    args = parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    if out == source or source in out.parents:
        raise SystemExit("La salida no puede estar dentro de la carpeta fuente.")
    out.mkdir(parents=True, exist_ok=True)

    recs = build_inventory(source, args.imgsz, args.small_face)
    by_name = {r["image"]: r for r in recs}
    auto, review = find_pairs(recs, args)
    decisions = load_decisions(args.review_dir / "review_decisions.csv")
    links = effective_links(auto, review, decisions)
    series = camera_series(recs, args.camera_window)
    series_dec = load_series_decisions(args.review_dir / "series_decisions.csv")
    links += series_links(series, series_dec)
    groups, split, plan = assign(by_name, links, args.ratios, args.seed, args.min_iou)
    leak_rows, current = current_leakage(args.current_manifest, groups) if args.current_manifest else ([], {})

    # --- archivos CSV
    inv_fields = ["image", "origin", "generic_name", "sha256", "bytes", "format", "raw_w", "raw_h",
                  "exif_orientation", "w", "h", "grayscale", "n_boxes", "min_face_px", "small_face",
                  "label_error", "error"]
    write_csv(out / "inventory.csv", recs, inv_fields)
    pair_fields = ["image_a", "image_b", "kind", "reasons", "phash_dist", "orb_inliers", "same_origin"]
    write_csv(out / "pairs_auto.csv", auto, pair_fields)
    write_csv(out / "pairs_review.csv", review, pair_fields)
    write_csv(out / "review_decisions_template.csv",
              [{**c, "decision": decisions.get(frozenset((c["image_a"], c["image_b"])), "")} for c in review],
              pair_fields + ["decision"])
    write_csv(out / "series_decisions_template.csv",
              [{"series": s["series"], "n_images": s["n_images"], "decision": series_dec.get(s["series"], ""),
                "images": " ; ".join(s["images"])} for s in series], ["series", "n_images", "decision", "images"])
    write_csv(out / "groups.csv",
              [{"group": g, "n_images": len(n), "partition": split[g], "images": " ; ".join(n)}
               for g, n in groups.items()], ["group", "n_images", "partition", "images"])
    write_csv(out / "proposed_split.csv",
              [{"image": n, **plan[n], "current_partition": current.get(n, "")} for n in sorted(plan)],
              ["image", "group", "variant_cluster", "partition", "action", "has_relatives", "exact_dup_of",
               "label_review", "current_partition"])
    write_csv(out / "leakage_current_split.csv", leak_rows, ["group", "n_images", "partitions", "images"])

    split_rows = [{"image": n, "sha256": by_name[n]["sha256"], "n_boxes": by_name[n]["n_boxes"],
                   "partition": plan[n]["partition"], "action": plan[n]["action"], "group": plan[n]["group"],
                   "has_relatives": plan[n]["has_relatives"], "exact_dup_of": plan[n]["exact_dup_of"],
                   "label_review": plan[n]["label_review"]} for n in sorted(plan)]
    split_fields = ["image", "sha256", "n_boxes", "partition", "action", "group", "has_relatives",
                    "exact_dup_of", "label_review"]
    args.split_out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.split_out, split_rows, split_fields)

    # --- resumen
    actions = Counter(p["action"] for p in plan.values())
    used = Counter(p["partition"] for p in plan.values() if p["action"] == "usar")
    used_boxes = Counter()
    for n, p in plan.items():
        if p["action"] == "usar":
            used_boxes[p["partition"]] += by_name[n]["n_boxes"]
    summary = {
        "source": _rel(args.source), "seed": args.seed, "ratios": list(args.ratios),
        "thresholds": {k: getattr(args, k) for k in
                       ("phash_strong", "phash_variant", "phash_suspect", "orb_same", "orb_review", "camera_window", "min_iou")},
        "decisions_loaded": len(decisions),
        "images": len(recs), "boxes": sum(r["n_boxes"] for r in recs),
        "unreadable_images": sum(bool(r["error"]) for r in recs),
        "label_errors": sum(bool(r["label_error"]) for r in recs),
        "exif_orientation_not_1": sum(r.get("exif_orientation", 1) != 1 for r in recs),
        "grayscale_images": sum(bool(r.get("grayscale")) for r in recs),
        "small_faces": sum(bool(r.get("small_face")) for r in recs),
        "image_sizes_top10": Counter(f"{r.get('w')}x{r.get('h')}" for r in recs).most_common(10),
        "auto_links": dict(Counter(f"{e['kind']}:{e['reasons']}" for e in auto)),
        "effective_links": dict(Counter(e["kind"] for e in links)),
        "review_candidates": dict(Counter(e["reasons"] for e in review)),
        "camera_series": {s["series"]: s["n_images"] for s in series},
        "camera_series_marked_distinct": sorted(k for k, v in series_dec.items() if v == "distinto"),
        "distinct_photos_estimate": len({p["variant_cluster"] for p in plan.values() if not p["exact_dup_of"]}),
        "rule_check_eval_images_with_relatives": sum(1 for p in plan.values()
                                                     if p["partition"] in {"val", "test"} and p["has_relatives"]),
        "groups_total": len(groups),
        "groups_with_more_than_one_image": sum(len(n) > 1 for n in groups.values()),
        "largest_groups": sorted((len(n) for n in groups.values()), reverse=True)[:8],
        "exact_duplicates_to_drop": actions.get("descartar_duplicado_exacto", 0),
        "double_annotations_inconsistent": [p["label_review"] for p in plan.values() if p["label_review"]],
        "current_split_leaking_groups": len(leak_rows),
        "current_split_leaking_images": sum(r["n_images"] for r in leak_rows),
        "groups_per_partition": dict(Counter(split.values())),
        "actions": dict(actions),
        "proposed_images_used": dict(used),
        "proposed_boxes_used": dict(used_boxes),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    split_meta = {
        "created": date.today().isoformat(),
        "source": _rel(args.source), "seed": args.seed, "ratios": list(args.ratios),
        "thresholds": summary["thresholds"],
        "review_files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in (args.review_dir / "review_decisions.csv", args.review_dir / "series_decisions.csv")
                         if f.is_file()},
        "split_csv_sha256": hashlib.sha256(args.split_out.read_bytes()).hexdigest(),
        "images_used": summary["proposed_images_used"], "boxes_used": summary["proposed_boxes_used"],
        "exact_duplicates_dropped": summary["exact_duplicates_to_drop"],
        "distinct_photos_estimate": summary["distinct_photos_estimate"],
        "rule_check_eval_images_with_relatives": summary["rule_check_eval_images_with_relatives"],
    }
    args.split_out.with_suffix(".json").write_text(json.dumps(split_meta, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    if summary["rule_check_eval_images_with_relatives"]:
        raise SystemExit("ERROR: hay imágenes emparentadas en val/test; revise la política.")

    if not args.no_sheets:
        make_review(out, by_name, groups, plan, review, current, series)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nReporte en: {out}\nDivisión en: {args.split_out}")


if __name__ == "__main__":
    main()
