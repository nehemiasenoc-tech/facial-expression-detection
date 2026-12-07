"""Auditoría de duplicados y división propuesta para la CLASIFICACIÓN de expresiones.

Solo lectura: no modifica ninguna imagen ni etiqueta de las fuentes.

Fuentes (fuera del repositorio por su tamaño; se indican con --archive y --reviewed):
  * --archive: dataset Roboflow "8 Facial Expressions you need" (carpetas train, valid y test,
    cada una con images/ y labels/). Formato YOLO: una caja por imagen con la clase de expresión.
  * --reviewed: imágenes revisadas a mano por el autor (Masck_separated), una carpeta por
    expresión (incluye JAFFE en PNG). Sus etiquetas MANDAN sobre las de archive.
En el CSV, la columna image es relativa a la raíz de su fuente: archive para source=archive,
reviewed para source=revisada/jaffe (reviewed_copy también es relativa a reviewed).

Política (decidida el 5 de diciembre de 2026):
  1. Dos niveles de agrupación:
     * foto: copias de una misma foto (SHA-256 idéntico o mismo original de Roboflow, quitando
       ".rf.<hash>"). Los nombres genéricos ("14_jpg", "image0001719_jpg", "20231116_234902_jpg")
       solo se enlazan si la imagen es casi idéntica (pHash) o ORB lo confirma.
     * grupo: foto + parientes (pHash casi idéntico con otro nombre, p. ej. fotogramas seguidos
       de un video) y, en JAFFE, todas las fotos de la misma persona. El grupo es la unidad de
       la división: nunca se reparte entre particiones. Puede ser conservador (unir de más).
  2. La etiqueta del autor (masck_separated) manda y se copia SOLO a las copias de la misma foto.
  3. Val y test contienen SOLO imágenes revisadas por el autor y sin parientes (o personas
     completas de JAFFE), repartidas 60/20/20 por clase (semilla 42). Las copias no revisadas
     de esas fotos se excluyen. Las revisadas con parientes van a train.
  4. El resto de archive va a train con su etiqueta original. Se descartan contempt y sleepy
     y los duplicados exactos.

Salidas:
  data/classification/classification_split.csv    una fila por imagen (división congelada)
  data/classification/classification_split.json   resumen
  results/classification/data_audit/              conflictos de etiqueta

Uso, desde la raíz del proyecto (rutas de ejemplo de la laptop del autor):
    python scripts/audit_classification.py \
        --archive "../DetectionEmotions_Plantilla/Code/Data/Recolectada/archive/8 Facial Expressions you need" \
        --reviewed ../DetectionEmotions_Plantilla/Code/Data/Clean/Masck_separated
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_NAMES = ["angry", "contempt", "disgust", "fear", "happy", "natural", "sad", "sleepy", "surprised"]
ARCHIVE_MAP = {"angry": "angry", "disgust": "disgust", "fear": "fear", "happy": "happy",
               "natural": "neutral", "sad": "sad", "surprised": "surprise"}  # contempt/sleepy -> fuera
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PARTS = ("train", "val", "test")

PHASH_SAME = 6        # <= : misma imagen (cualquier nombre)
PHASH_GENERIC = 12    # <= : enlaza nombres genéricos iguales
ORB_SAME = 25         # inliers RANSAC para confirmar copias con nombre genérico


# ----------------------------------------------------------------------------- utilidades
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rf_base(name: str) -> str:
    return re.sub(r"\.rf\.[0-9a-f]+\.\w+$", "", name)


def is_generic(base: str) -> bool:
    return re.fullmatch(r"(\d+|image\d*|img[_-]?\d*|\d{8}_\d{6})_(jpg|jpeg|png)", base, re.I) is not None


def read_gray(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return img


def phash_pair(gray: np.ndarray) -> tuple[int, int]:
    def ph(g):
        small = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        d = cv2.dct(small)[:8, :8].flatten()
        med = np.median(d[1:])
        bits = (d > med).astype(np.uint8)
        return int("".join(map(str, bits)), 2)
    return ph(gray), ph(cv2.flip(gray, 1))


def ham(a: int, b: int) -> int:
    return (a ^ b).bit_count()


_orb = cv2.ORB_create(1500)
_bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def orb_inliers(g1: np.ndarray, g2: np.ndarray) -> int:
    def prep(g):
        s = 512 / max(g.shape)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
        return cv2.equalizeHist(g)
    best = 0
    k1, d1 = _orb.detectAndCompute(prep(g1), None)
    for g in (g2, cv2.flip(g2, 1)):
        k2, d2 = _orb.detectAndCompute(prep(g), None)
        if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
            continue
        good = [m for m, n in (p for p in _bf.knnMatch(d1, d2, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            continue
        src = np.float32([k1[m.queryIdx].pt for m in good])
        dst = np.float32([k2[m.trainIdx].pt for m in good])
        _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if mask is not None:
            best = max(best, int(mask.sum()))
    return best


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


# ----------------------------------------------------------------------------- carga
def load_archive(raw: Path) -> list[dict]:
    rows = []
    for split in ("train", "valid", "test"):
        for img in sorted((raw / split / "images").iterdir()):
            if img.suffix.lower() not in IMAGE_EXT:
                continue
            lab = raw / split / "labels" / f"{img.stem}.txt"
            boxes = [l.split() for l in lab.read_text().splitlines() if len(l.split()) >= 5] if lab.exists() else []
            cls = ARCHIVE_NAMES[int(boxes[0][0])] if len(boxes) == 1 else None
            rows.append(dict(source="archive", origin_split=split, path=img, file=img.name, base=rf_base(img.name),
                             label_archive=cls, n_boxes=len(boxes),
                             box=" ".join(boxes[0][1:5]) if len(boxes) == 1 else ""))
    return rows


def load_reviewed(raw: Path) -> list[dict]:
    rows = []
    for folder in sorted(p for p in raw.iterdir() if p.is_dir()):
        label = folder.name.lower()
        if label not in CLASSES:
            raise SystemExit(f"Carpeta de clase desconocida en masck_separated: {folder.name}")
        for img in sorted(folder.iterdir()):
            if img.suffix.lower() not in IMAGE_EXT:
                continue
            jaffe = re.fullmatch(r"([A-Z]{2})\.([A-Z]{2})\d*\.\d+\.(png|tiff?)", img.name)
            rows.append(dict(source="jaffe" if jaffe else "revisada", origin_split="", path=img, file=img.name,
                             base=rf_base(img.name), label_user=label,
                             person=jaffe.group(1) if jaffe else ""))
    return rows


# ----------------------------------------------------------------------------- principal
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--archive", type=Path, required=True, help="raíz del dataset 8 Facial Expressions you need")
    ap.add_argument("--reviewed", type=Path, required=True, help="carpeta Masck_separated (una subcarpeta por clase)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=float, default=0.20)
    ap.add_argument("--test", type=float, default=0.20)
    args = ap.parse_args()
    root = args.root
    raw_a, raw_m = args.archive, args.reviewed
    out_dir = root / "results/classification/data_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    archive, reviewed = load_archive(raw_a), load_reviewed(raw_m)
    print(f"archive: {len(archive)} imágenes | revisadas: {len(reviewed)}")

    # 1. huellas
    for i, r in enumerate(archive + reviewed):
        try:
            g = read_gray(r["path"])
            r["sha256"] = sha256(r["path"])
        except FileNotFoundError:  # la carpeta cambió durante la auditoría
            r["missing"] = True
            continue
        if g is None:
            r.update(ph=None, phm=None, w=0, h=0)
        else:
            r["ph"], r["phm"] = phash_pair(g)
            r["h"], r["w"] = g.shape
        if i % 10000 == 0:
            print(f"  huellas {i}/{len(archive) + len(reviewed)}")
    missing = [r["file"] for r in archive + reviewed if r.get("missing")]
    if missing:
        print(f"AVISO: {len(missing)} archivos desaparecieron durante la auditoría (se omiten): {missing[:5]}")
    archive = [r for r in archive if not r.get("missing")]
    reviewed = [r for r in reviewed if not r.get("missing")]

    # 2. revisadas idénticas a un archivo de archive -> un solo registro (archivo de archive + etiqueta del autor)
    by_sha = defaultdict(list)
    for r in archive:
        by_sha[r["sha256"]].append(r)
    by_name = {r["file"]: r for r in archive}
    items, review_conflicts = list(archive), []
    for r in reviewed:
        twins = by_sha.get(r["sha256"])
        if twins:
            for t in twins:
                if t.get("label_user") and t["label_user"] != r["label_user"]:
                    review_conflicts.append((r["file"], t["label_user"], r["label_user"]))
                t["label_user"] = r["label_user"]
                t["reviewed_path"] = str(r["path"])
            continue
        same = by_name.get(r["file"])
        if same and same["w"] == r["w"] and same["h"] == r["h"]:
            r["box"] = same["box"]
        r.setdefault("box", "")
        items.append(r)

    # 3. agrupación en dos niveles
    #    foto  = copias de UNA misma foto (SHA, original de Roboflow). Solo aquí se propaga la etiqueta del autor.
    #    grupo = foto + parientes (casi idénticas con otro nombre, fotogramas seguidos, misma persona en JAFFE).
    #            Es la unidad de la división: un grupo nunca se reparte entre particiones.
    n = len(items)
    uf_p, uf_g = UF(n), UF(n)

    def link_photo(a, b):
        uf_p.union(a, b)
        uf_g.union(a, b)

    first = {}
    for i, r in enumerate(items):  # SHA idéntico
        if r["sha256"] in first:
            link_photo(first[r["sha256"]], i)
        else:
            first[r["sha256"]] = i
    base_idx = defaultdict(list)
    for i, r in enumerate(items):
        if r["source"] != "jaffe":
            base_idx[r["base"]].append(i)
    generic_checked = generic_linked = 0
    for base, idx in base_idx.items():
        if len(idx) < 2:
            continue
        if not is_generic(base):  # mismo original de Roboflow
            for j in idx[1:]:
                link_photo(idx[0], j)
            continue
        for a in range(len(idx)):  # nombre genérico: solo si es la misma imagen
            for b in range(a + 1, len(idx)):
                ra, rb = items[idx[a]], items[idx[b]]
                if ra["ph"] is None or rb["ph"] is None:
                    continue
                d = min(ham(ra["ph"], rb["ph"]), ham(ra["ph"], rb["phm"]))
                ok = d <= PHASH_SAME
                if not ok and d <= 24 and (ra.get("label_user") or rb.get("label_user")
                                           or ra["source"] != "archive" or rb["source"] != "archive"):
                    generic_checked += 1
                    ok = orb_inliers(read_gray(ra["path"]), read_gray(rb["path"])) >= ORB_SAME
                if ok:
                    generic_linked += 1
                    link_photo(idx[a], idx[b])
    # parientes: pHash casi idéntico con cualquier nombre (índice por bandas de 16 bits)
    bands = defaultdict(list)
    for i, r in enumerate(items):
        if r["ph"] is not None:
            for k in range(4):
                bands[(k, (r["ph"] >> (16 * k)) & 0xFFFF)].append(i)
    phash_links = 0
    for i, r in enumerate(items):
        if r["ph"] is None:
            continue
        for h in (r["ph"], r["phm"]):
            cand = set()
            for k in range(4):
                bucket = bands.get((k, (h >> (16 * k)) & 0xFFFF), [])
                if len(bucket) <= 3000:
                    cand.update(bucket)
            for j in cand:
                if j > i and ham(h, items[j]["ph"]) <= PHASH_SAME and uf_g.find(i) != uf_g.find(j):
                    uf_g.union(i, j)
                    phash_links += 1
    person_first = {}  # JAFFE: misma persona
    for i, r in enumerate(items):
        if r["source"] == "jaffe":
            if r["person"] in person_first:
                uf_g.union(person_first[r["person"]], i)
            else:
                person_first[r["person"]] = i
    photos, groups = defaultdict(list), defaultdict(list)
    for i in range(n):
        photos[uf_p.find(i)].append(i)
        groups[uf_g.find(i)].append(i)
    print(f"fotos: {len(photos)} | grupos: {len(groups)} | enlaces pHash: {phash_links} | "
          f"genéricos enlazados: {generic_linked} (ORB revisados: {generic_checked})")

    # 4. etiquetas finales (el autor manda dentro de la MISMA foto)
    photo_conflicts = []
    for pid, idx in photos.items():
        users = {items[i]["label_user"] for i in idx if items[i].get("label_user")}
        if len(users) > 1:
            photo_conflicts.append((pid, sorted(users), [items[i]["file"] for i in idx][:6]))
        for i in idx:
            r = items[i]
            r["photo"] = f"p{pid:06d}"
            r["photo_conflict"] = len(users) > 1
            if r.get("label_user"):
                r["label_final"], r["label_source"] = r["label_user"], "autor"
            elif len(users) == 1:
                r["label_final"], r["label_source"] = next(iter(users)), "autor_copia_misma_foto"
            elif len(users) > 1:
                r["label_final"], r["label_source"] = "", "conflicto_autor"
            elif r.get("label_archive") in ARCHIVE_MAP:
                r["label_final"], r["label_source"] = ARCHIVE_MAP[r["label_archive"]], "archive"
            else:
                r["label_final"], r["label_source"] = "", "sin_clase_valida"
    for gid, idx in groups.items():
        n_photos = len({items[i]["photo"] for i in idx})
        for i in idx:
            items[i]["group"] = f"g{gid:06d}"
            items[i]["group_size"] = len(idx)
            items[i]["group_photos"] = n_photos

    # 5. división: val/test solo con fotos revisadas SIN parientes (o personas completas de JAFFE)
    rng = random.Random(args.seed)
    eligible = defaultdict(list)
    jaffe_gids, reviewed_with_relatives = [], 0
    for gid, idx in groups.items():
        if any(items[i]["source"] == "jaffe" for i in idx):
            jaffe_gids.append(gid)
            continue
        rev = [i for i in idx if items[i].get("label_user")]
        if not rev:
            continue
        if items[idx[0]]["group_photos"] == 1 and not items[rev[0]]["photo_conflict"]:
            eligible[items[rev[0]]["label_user"]].append(gid)
        else:
            reviewed_with_relatives += len(rev)
    part_of = {}
    n_rev = {lab: len(eligible[lab]) for lab in CLASSES}
    for lab in CLASSES:
        gl = sorted(eligible[lab])
        rng.shuffle(gl)
        nv, nt = round(len(gl) * args.val), round(len(gl) * args.test)
        for k, gid in enumerate(gl):
            part_of[gid] = "val" if k < nv else "test" if k < nv + nt else "train"
    jaffe_gids.sort()
    rng.shuffle(jaffe_gids)
    nv, nt = round(len(jaffe_gids) * args.val), round(len(jaffe_gids) * args.test)
    for k, gid in enumerate(jaffe_gids):
        part_of[gid] = "val" if k < nv else "test" if k < nv + nt else "train"
    print(f"revisadas elegibles para val/test (sin parientes): {n_rev} | revisadas con parientes -> train: "
          f"{reviewed_with_relatives}")
    group_conflicts = photo_conflicts

    seen_sha = set()
    for gid, idx in groups.items():
        part = part_of.get(gid, "train")
        for i in sorted(idx, key=lambda i: (items[i]["source"] == "archive", items[i]["file"])):
            r = items[i]
            r["partition"] = part
            reviewed_img = bool(r.get("label_user"))
            if r["label_source"] == "conflicto_autor":
                r["action"] = "revisar_conflicto_etiqueta"
            elif not r["label_final"]:
                r["action"] = "excluir_clase_fuera_de_alcance"
            elif r["source"] == "archive" and r["n_boxes"] != 1:
                r["action"] = "excluir_cajas_invalidas"
            elif part in ("val", "test") and not reviewed_img:
                r["action"] = "excluir_copia_no_revisada_de_evaluacion"
            elif r["sha256"] in seen_sha:
                r["action"] = "descartar_duplicado_exacto"
            else:
                r["action"] = "usar"
            if r["action"] == "usar":
                seen_sha.add(r["sha256"])
            if r["photo_conflict"]:
                r["note"] = "misma foto con etiquetas del autor distintas: revisar"

    # 6. salidas
    def rel(p, source):
        base = raw_a if source == "archive" else raw_m
        return Path(p).relative_to(base).as_posix()
    cols = ["source", "image", "origin_split", "sha256", "photo", "group", "group_size", "group_photos", "label_archive", "label_user",
            "label_final", "label_source", "partition", "action", "box", "img_w", "img_h", "box_w_px", "box_h_px",
            "reviewed_copy", "note"]
    split_csv = root / "data/classification/classification_split.csv"
    stats = defaultdict(Counter)
    crop_sizes = defaultdict(list)
    with split_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in sorted(items, key=lambda r: (r["group"], r["file"])):
            bw = bh = ""
            if r.get("box"):
                _, _, w, h = map(float, r["box"].split())
                bw, bh = round(w * r["w"]), round(h * r["h"])
            wr.writerow(dict(source=r["source"], image=rel(r["path"], r["source"]), origin_split=r["origin_split"],
                             sha256=r["sha256"], photo=r["photo"], group=r["group"], group_size=r["group_size"],
                             group_photos=r["group_photos"],
                             label_archive=r.get("label_archive") or "", label_user=r.get("label_user") or "",
                             label_final=r["label_final"], label_source=r["label_source"], partition=r["partition"],
                             action=r["action"], box=r.get("box", ""), img_w=r["w"], img_h=r["h"],
                             box_w_px=bw, box_h_px=bh, reviewed_copy=rel(r["reviewed_path"], "revisada") if r.get("reviewed_path") else "",
                             note=r.get("note", "")))
            if r["action"] == "usar":
                stats[r["partition"]][r["label_final"]] += 1
                if bw:
                    crop_sizes[r["label_final"]].append(min(bw, bh))
    actions = Counter(r["action"] for r in items)
    by_source = Counter((r["source"], r["action"]) for r in items)
    leak = sum(1 for idx in groups.values()
               if len({items[i]["partition"] for i in idx if items[i]["action"] == "usar"}) > 1)
    eval_unreviewed = sum(1 for r in items if r["action"] == "usar" and r["partition"] != "train"
                          and not r.get("label_user"))
    crop = {c: dict(n=len(v), mediana=int(np.median(v)) if v else None,
                    p10=int(np.percentile(v, 10)) if v else None,
                    menores_48px=int(sum(x < 48 for x in v))) for c, v in crop_sizes.items()}
    summary = dict(
        seed=args.seed, val=args.val, test=args.test,
        images_archive=len(archive), images_reviewed=len(reviewed),
        reviewed_identical_to_archive=sum(1 for r in archive if r.get("label_user")),
        photos=len(photos), groups=len(groups), reviewed_eligible_eval=n_rev,
        reviewed_with_relatives_to_train=reviewed_with_relatives, phash_links=phash_links, generic_linked=generic_linked,
        actions=dict(actions), by_source={f"{s}|{a}": v for (s, a), v in sorted(by_source.items())},
        counts={p: {c: stats[p][c] for c in CLASSES} for p in PARTS},
        totals={p: sum(stats[p].values()) for p in PARTS},
        crop_min_side_px=crop,
        checks=dict(groups_crossing_partitions=leak, unreviewed_in_val_test=eval_unreviewed,
                    reviewed_label_conflicts=len(review_conflicts), group_label_conflicts=len(group_conflicts)),
        label_changes_by_author=dict(Counter(
            f"{ARCHIVE_MAP.get(r['label_archive'], r['label_archive'])}->{r['label_user']}"
            for r in items if r.get("label_user") and r.get("label_archive")
            and ARCHIVE_MAP.get(r["label_archive"]) != r["label_user"]).most_common()),
    )
    (root / "data/classification/classification_split.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out_dir / "conflictos_etiqueta.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["foto", "etiquetas_del_autor", "archivos"])
        for gid, labs, files in group_conflicts:
            wr.writerow([f"p{gid:06d}", "|".join(labs), "|".join(files)])

    print(json.dumps({k: summary[k] for k in ("actions", "counts", "totals", "checks")}, indent=2,
                     ensure_ascii=False))
    print("Escrito:", split_csv)


if __name__ == "__main__":
    main()
