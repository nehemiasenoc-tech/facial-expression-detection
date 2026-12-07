"""Entrena el clasificador híbrido de expresiones por etapas: CNN, MLP y fusión.

Etapas (--stage):
  cnn     CNN desde cero con TODO el train de data/classification (dataset A, ≈62 000 recortes).
          - Entrada: recorte en gris de 96 px (app/services/classification.cnn_input).
          - Muestreo balanceado: cada clase pesa lo mismo y, dentro de la clase, cada FOTO pesa lo
            mismo (las copias aumentadas de Roboflow no se sobrerrepresentan).
          - Aumento por lote: espejo, rotación ±10°, escala 0,9-1,1, desplazamiento ±6 %, brillo/contraste.
          - Pérdida con label smoothing 0,1 (las etiquetas de archive tienen ruido).
          - Se guarda el mejor modelo según F1 macro en val (solo imágenes revisadas).
  mlp     MLP con los puntos de MediaPipe de las imágenes revisadas (dataset B, data/landmarks).
          Compara tres tipos de características (blendshapes, landmarks, both), 3 semillas cada uno,
          y elige el de mejor F1 macro medio en val.
  fusion  Congela CNN y MLP y entrena solo la capa de fusión con el train revisado. Además calcula
          una fusión simple (promedio ponderado de probabilidades, peso elegido en val) como referencia.
  all     las tres, en orden.

Test NO se usa aquí; lo usa solo scripts/evaluate_models.py.

Salidas: results/classification/training/{cnn,mlp,fusion}/ con best.pt, history.csv, curvas y
metrics.json. Los pesos elegidos se copian después a models/ en la laptop.

Uso, desde la raíz del proyecto:
    python scripts/train_classifier.py --stage all
    python scripts/train_classifier.py --stage cnn --epochs-cnn 2 --limit 2000     # prueba corta
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite importar app/ desde scripts/

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from app.services.classification import (  # noqa: E402
    CLASSES, CNN_SIZE, MLP_FEATURE_MODES, ExpressionCNN, FusionHead, LandmarkMLP, classification_metrics,
    cnn_input, cnn_tensor, load_checkpoint, mlp_features, save_checkpoint,
)

CLS_INDEX = {c: i for i, c in enumerate(CLASSES)}


# ============================================================================ utilidades
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(arg: str | None) -> torch.device:
    if arg:
        return torch.device(arg if arg in ("cpu", "cuda") or arg.startswith("cuda") else f"cuda:{arg}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_gray(paths: list[Path], size: int, workers: int) -> np.ndarray:
    def one(p: Path) -> np.ndarray:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        return cnn_input(img, size)
    with ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(one, paths, chunksize=256)))


def write_history(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def plot_history(path: Path, rows: list[dict], title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [r["train_loss"] for r in rows], label="train")
    ax[0].plot(ep, [r["val_loss"] for r in rows], label="val")
    ax[0].set_title("pérdida")
    ax[0].legend()
    ax[1].plot(ep, [r["train_acc"] for r in rows], label="train acc")
    ax[1].plot(ep, [r["val_acc"] for r in rows], label="val acc")
    ax[1].plot(ep, [r["val_macro_f1"] for r in rows], label="val F1 macro")
    ax[1].set_title("métricas")
    ax[1].legend()
    for a in ax:
        a.set_xlabel("época")
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def env_info(device: torch.device) -> dict:
    return {"python": platform.python_version(), "torch": torch.__version__, "device": str(device),
            "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "threads": torch.get_num_threads(), "host": platform.node()}


def read_manifest() -> list[dict]:
    path = ROOT / "data/classification/manifest.csv"
    if not path.is_file():
        raise SystemExit(f"No existe {path}. Ejecute primero scripts/prepare_classification.py")
    return list(csv.DictReader(path.open(encoding="utf-8")))


def read_landmarks() -> tuple[dict, list[dict]]:
    npz = ROOT / "data/landmarks/landmarks.npz"
    if not npz.is_file():
        raise SystemExit(f"No existe {npz}. Ejecute primero scripts/extract_landmarks.py (laptop)")
    d = dict(np.load(npz))
    rows = list(csv.DictReader((ROOT / "data/landmarks/landmarks_index.csv").open(encoding="utf-8")))
    if [r["crop"] for r in rows] != list(d["crop"]):
        raise SystemExit("landmarks.npz y landmarks_index.csv no coinciden; vuelva a extraer los puntos")
    return d, rows


# ============================================================================ CNN
def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Aumento por lote sobre x float (B, 1, H, W) en [0, 1]."""
    b, dev = x.shape[0], x.device
    u = lambda lo, hi: (torch.rand(b, generator=gen) * (hi - lo) + lo).to(dev)  # noqa: E731
    flip = (torch.rand(b, generator=gen) < 0.5).to(dev)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    ang = u(-10, 10) * math.pi / 180
    scale = u(0.9, 1.1)
    tx, ty = u(-0.06, 0.06), u(-0.06, 0.06)
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    contrast, bright = u(0.75, 1.25)[:, None, None, None], u(-0.1, 0.1)[:, None, None, None]
    mean = x.mean(dim=(2, 3), keepdim=True)
    return ((x - mean) * contrast + mean + bright).clamp(0, 1)


@torch.no_grad()
def predict_cnn(model: nn.Module, x_u8: torch.Tensor, device: torch.device, batch: int = 512,
                features: bool = False):
    model.eval()
    logits, feats = [], []
    for i in range(0, len(x_u8), batch):
        xb = cnn_tensor(x_u8[i:i + batch]).to(device)
        out, f = model(xb, return_features=True)
        logits.append(out.float().cpu())
        feats.append(f.float().cpu())
    logits = torch.cat(logits)
    return (logits, torch.cat(feats)) if features else logits


def train_cnn(args, device: torch.device, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest()
    train = [r for r in rows if r["partition"] == "train"]
    val = [r for r in rows if r["partition"] == "val"]
    if args.limit:
        random.Random(args.seed).shuffle(train)
        train = train[:args.limit]
    crops = ROOT / "data/classification"
    t0 = time.time()
    print(f"[cnn] cargando {len(train)} train + {len(val)} val en gris {CNN_SIZE}px ...", flush=True)
    x_train = torch.from_numpy(load_gray([crops / r["crop"] for r in train], CNN_SIZE, args.workers)).unsqueeze(1)
    x_val = torch.from_numpy(load_gray([crops / r["crop"] for r in val], CNN_SIZE, args.workers)).unsqueeze(1)
    y_train = torch.tensor([CLS_INDEX[r["label"]] for r in train])
    y_val = np.array([CLS_INDEX[r["label"]] for r in val])
    print(f"[cnn] cargado en {time.time() - t0:.0f} s", flush=True)

    # muestreo: clases iguales y, dentro de cada clase, fotos iguales
    photo_copies = Counter(r["photo"] for r in train)
    photos_per_class = Counter()
    for photo, label in {(r["photo"], r["label"]) for r in train}:
        photos_per_class[label] += 1
    weights = torch.tensor([1.0 / (photos_per_class[r["label"]] * photo_copies[r["photo"]]) for r in train],
                           dtype=torch.double)

    set_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    kwargs = {"n_classes": len(CLASSES), "in_channels": 1, "dropout": 0.4}
    model = ExpressionCNN(**kwargs).to(device)
    steps = math.ceil(len(train) / args.batch_cnn)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_cnn, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr_cnn, total_steps=args.epochs_cnn * steps,
                                                pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    use_amp = device.type == "cuda"
    config = {"input": "gris", "size": CNN_SIZE, "normalization": "(x/255 - 0.5) / 0.5",
              "crop": "data/classification/preprocessing.json", "seed": args.seed}

    history, best_f1, best_epoch, bad = [], -1.0, 0, 0
    for epoch in range(1, args.epochs_cnn + 1):
        model.train()
        t_ep = time.time()
        order = torch.multinomial(weights, len(train), replacement=True, generator=gen)
        tot_loss = tot_ok = seen = 0
        for s in range(steps):
            idx = order[s * args.batch_cnn:(s + 1) * args.batch_cnn]
            if len(idx) < 2:  # BatchNorm necesita al menos 2 muestras
                continue
            xb = x_train[idx].to(device).float() / 255.0
            xb = (augment(xb, gen) - 0.5) / 0.5
            yb = y_train[idx].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xb)
                loss = loss_fn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(idx)
            tot_ok += (logits.argmax(1) == yb).sum().item()
            seen += len(idx)
        val_logits = predict_cnn(model, x_val, device)
        val_loss = F.cross_entropy(val_logits, torch.from_numpy(y_val)).item()
        m = classification_metrics(y_val, val_logits.argmax(1).numpy())
        row = {"epoch": epoch, "train_loss": round(tot_loss / seen, 5), "train_acc": round(tot_ok / seen, 5),
               "val_loss": round(val_loss, 5), "val_acc": round(m["accuracy"], 5),
               "val_macro_f1": round(m["macro_f1"], 5), "lr": sched.get_last_lr()[0],
               "seconds": round(time.time() - t_ep, 1)}
        history.append(row)
        print(f"[cnn] época {epoch}/{args.epochs_cnn} | {row}", flush=True)
        save_checkpoint(out / "last.pt", model, kwargs, {**config, "epoch": epoch})
        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = m["macro_f1"], epoch, 0
            save_checkpoint(out / "best.pt", model, kwargs, {**config, "epoch": epoch, "val": m})
        else:
            bad += 1
            if bad >= args.patience_cnn:
                print(f"[cnn] parada temprana: {bad} épocas sin mejorar", flush=True)
                break
        write_history(out / "history.csv", history)
    write_history(out / "history.csv", history)
    plot_history(out / "curves.png", history, f"CNN (mejor época {best_epoch}, val F1 macro {best_f1:.3f})")
    _, cfg = load_checkpoint(out / "best.pt")
    summary = {"best_epoch": best_epoch, "val": cfg["val"], "train_images": len(train),
               "train_photos": len(photo_copies), "epochs_run": len(history),
               "params": sum(p.numel() for p in model.parameters()),
               "args": {k: v for k, v in vars(args).items() if k.endswith("cnn") or k in ("seed", "limit")},
               "env": env_info(device), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[cnn] listo: mejor época {best_epoch}, val F1 macro {best_f1:.4f}", flush=True)


# ============================================================================ MLP
def fit_mlp(x_tr, y_tr, x_va, y_va, args, device, seed: int):
    set_seed(seed)
    kwargs = {"in_dim": x_tr.shape[1], "n_classes": len(CLASSES), "hidden": 256, "embed": 128, "dropout": 0.4}
    model = LandmarkMLP(**kwargs).to(device)
    counts = np.bincount(y_tr, minlength=len(CLASSES))
    cw = torch.tensor(len(y_tr) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    xt, yt = torch.from_numpy(x_tr).to(device), torch.from_numpy(y_tr).to(device)
    xv = torch.from_numpy(x_va).to(device)
    gen = torch.Generator().manual_seed(seed)
    history, best, best_state, bad = [], (-1.0, 0), None, 0
    for epoch in range(1, args.epochs_mlp + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=gen).to(device)
        tot_loss = tot_ok = 0.0
        for i in range(0, len(xt), 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            xb = xt[idx] + 0.05 * torch.randn(xt[idx].shape, generator=gen).to(device)
            logits = model(xb)
            loss = loss_fn(logits, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_ok += (logits.argmax(1) == yt[idx]).sum().item()
        model.eval()
        with torch.no_grad():
            vl = model(xv).cpu()
        m = classification_metrics(y_va, vl.argmax(1).numpy())
        history.append({"epoch": epoch, "train_loss": round(tot_loss / len(xt), 5),
                        "train_acc": round(tot_ok / len(xt), 5),
                        "val_loss": round(F.cross_entropy(vl, torch.from_numpy(y_va)).item(), 5),
                        "val_acc": round(m["accuracy"], 5), "val_macro_f1": round(m["macro_f1"], 5)})
        if m["macro_f1"] > best[0]:
            best, bad = (m["macro_f1"], epoch), 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_m = m
        else:
            bad += 1
            if bad >= args.patience_mlp:
                break
    model.load_state_dict(best_state)
    return model, kwargs, best_m, best[1], history


def train_mlp(args, device: torch.device, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    d, rows = read_landmarks()
    part = np.array([r["partition"] for r in rows])
    y = np.array([CLS_INDEX[r["label"]] for r in rows])
    found = d["found"]
    tr, va = (part == "train") & found, (part == "val") & found
    print(f"[mlp] train {tr.sum()} | val {va.sum()} (con puntos)", flush=True)
    comparison, results = [], {}
    for mode in MLP_FEATURE_MODES:
        x = mlp_features(d["blendshapes"], d["landmarks_norm"], mode)
        mean, std = x[tr].mean(0), x[tr].std(0) + 1e-6
        xs = ((x - mean) / std).astype(np.float32)
        runs = []
        for seed in (args.seed, args.seed + 1, args.seed + 2):
            model, kwargs, m, ep, hist = fit_mlp(xs[tr], y[tr], xs[va], y[va], args, device, seed)
            runs.append((m["macro_f1"], seed, model, kwargs, m, ep, hist))
            print(f"[mlp] {mode:11s} semilla {seed}: val F1 macro {m['macro_f1']:.4f} (época {ep})", flush=True)
        f1s = [r[0] for r in runs]
        comparison.append({"features": mode, "dim": x.shape[1], "val_macro_f1_mean": round(float(np.mean(f1s)), 4),
                           "val_macro_f1_std": round(float(np.std(f1s)), 4),
                           "val_macro_f1_best": round(float(max(f1s)), 4)})
        results[mode] = (max(runs, key=lambda r: r[0]), mean, std)
    best_mode = max(comparison, key=lambda c: c["val_macro_f1_mean"])["features"]
    (_, seed, model, kwargs, m, ep, hist), mean, std = results[best_mode]
    config = {"features": best_mode, "mean": mean.tolist(), "std": std.tolist(), "seed": seed, "epoch": ep,
              "val": m, "noise_std": 0.05}
    save_checkpoint(out / "best.pt", model, kwargs, config)
    write_history(out / "history.csv", hist)
    plot_history(out / "curves.png", hist, f"MLP ({best_mode}, val F1 macro {m['macro_f1']:.3f})")
    write_history(out / "feature_comparison.csv", comparison)
    summary = {"chosen_features": best_mode, "comparison": comparison, "val": m, "best_epoch": ep,
               "train_samples": int(tr.sum()), "val_samples": int(va.sum()), "env": env_info(device)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[mlp] elegido: {best_mode} | val F1 macro {m['macro_f1']:.4f}", flush=True)


# ============================================================================ fusión
def reviewed_inputs(cnn_path: Path, mlp_path: Path, device: torch.device, workers: int) -> dict:
    """Vectores y probabilidades de CNN y MLP (congeladas) para todas las imágenes revisadas."""
    d, rows = read_landmarks()
    cnn, _ = load_checkpoint(cnn_path, device)
    mlp, mcfg = load_checkpoint(mlp_path, device)
    x_u8 = torch.from_numpy(load_gray([ROOT / "data/classification" / r["crop"] for r in rows], CNN_SIZE, workers))
    cnn_logits, cnn_feat = predict_cnn(cnn, x_u8.unsqueeze(1), device, features=True)
    x = mlp_features(d["blendshapes"], d["landmarks_norm"], mcfg["features"])
    xs = torch.from_numpy(((x - np.array(mcfg["mean"])) / np.array(mcfg["std"])).astype(np.float32)).to(device)
    with torch.no_grad():
        mlp_logits, mlp_feat = mlp(xs, return_features=True)
    return {"rows": rows, "partition": np.array([r["partition"] for r in rows]),
            "y": np.array([CLS_INDEX[r["label"]] for r in rows]), "found": d["found"],
            "cnn_logits": cnn_logits, "cnn_feat": cnn_feat,
            "mlp_logits": mlp_logits.cpu(), "mlp_feat": mlp_feat.cpu()}


def train_fusion(args, device: torch.device, out: Path, training: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cnn_path, mlp_path = training / "cnn/best.pt", training / "mlp/best.pt"
    for p in (cnn_path, mlp_path):
        if not p.is_file():
            raise SystemExit(f"Falta {p}: entrene antes la etapa correspondiente")
    z = reviewed_inputs(cnn_path, mlp_path, device, args.workers)
    part, y, found = z["partition"], z["y"], z["found"]
    tr, va = (part == "train") & found, (part == "val") & found
    cnn_train_acc = classification_metrics(y[part == "train"], z["cnn_logits"][part == "train"].argmax(1).numpy())
    cnn_val_acc = classification_metrics(y[part == "val"], z["cnn_logits"][part == "val"].argmax(1).numpy())
    print(f"[fusion] CNN en revisadas: train acc {cnn_train_acc['accuracy']:.3f} | val acc "
          f"{cnn_val_acc['accuracy']:.3f}", flush=True)

    # 1) capa de fusión aprendida
    set_seed(args.seed)
    kwargs = {"cnn_dim": z["cnn_feat"].shape[1], "mlp_dim": z["mlp_feat"].shape[1], "n_classes": len(CLASSES),
              "hidden": 128, "dropout": 0.5}
    head = FusionHead(**kwargs).to(device)
    counts = np.bincount(y[tr], minlength=len(CLASSES))
    cw = torch.tensor(tr.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
    ct, mt, yt = z["cnn_feat"][tr].to(device), z["mlp_feat"][tr].to(device), torch.from_numpy(y[tr]).to(device)
    cv_, mv = z["cnn_feat"][va].to(device), z["mlp_feat"][va].to(device)
    gen = torch.Generator().manual_seed(args.seed)
    history, best_f1, best_ep, bad, best_state = [], -1.0, 0, 0, None
    for epoch in range(1, args.epochs_fusion + 1):
        head.train()
        perm = torch.randperm(len(yt), generator=gen).to(device)
        tot_loss = tot_ok = 0.0
        for i in range(0, len(yt), 64):
            idx = perm[i:i + 64]
            logits = head(ct[idx], mt[idx])
            loss = loss_fn(logits, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_ok += (logits.argmax(1) == yt[idx]).sum().item()
        head.eval()
        with torch.no_grad():
            vl = head(cv_, mv).cpu()
        m = classification_metrics(y[va], vl.argmax(1).numpy())
        history.append({"epoch": epoch, "train_loss": round(tot_loss / len(yt), 5),
                        "train_acc": round(tot_ok / len(yt), 5),
                        "val_loss": round(F.cross_entropy(vl, torch.from_numpy(y[va])).item(), 5),
                        "val_acc": round(m["accuracy"], 5), "val_macro_f1": round(m["macro_f1"], 5)})
        if m["macro_f1"] > best_f1:
            best_f1, best_ep, bad, best_m = m["macro_f1"], epoch, 0, m
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience_fusion:
                break
    head.load_state_dict(best_state)

    # 2) referencia simple: promedio ponderado de probabilidades, peso elegido en val
    p_cnn, p_mlp = z["cnn_logits"][va].softmax(1).numpy(), z["mlp_logits"][va].softmax(1).numpy()
    alphas = [round(a, 2) for a in np.arange(0, 1.0001, 0.05)]
    scores = [classification_metrics(y[va], (a * p_cnn + (1 - a) * p_mlp).argmax(1))["macro_f1"] for a in alphas]
    alpha = alphas[int(np.argmax(scores))]

    config = {"cnn_checkpoint": "results/classification/training/cnn/best.pt",
              "mlp_checkpoint": "results/classification/training/mlp/best.pt",
              "late_fusion_alpha_cnn": alpha, "epoch": best_ep, "val": best_m,
              "no_landmarks_policy": "si MediaPipe no encuentra la cara se usa solo la CNN"}
    save_checkpoint(out / "best.pt", head, kwargs, config)
    write_history(out / "history.csv", history)
    plot_history(out / "curves.png", history, f"Fusión (val F1 macro {best_f1:.3f})")
    summary = {"val": best_m, "best_epoch": best_ep, "late_fusion_alpha_cnn": alpha,
               "late_fusion_val_macro_f1": round(float(max(scores)), 4),
               "late_fusion_curve": dict(zip(map(str, alphas), [round(s, 4) for s in scores])),
               "cnn_on_reviewed_train_accuracy": cnn_train_acc["accuracy"],
               "cnn_on_val_accuracy": cnn_val_acc["accuracy"],
               "note": "Si la exactitud de la CNN en el train revisado es mucho mayor que en val, la fusión "
                       "puede confiar de más en la CNN (la CNN vio esas imágenes al entrenar).",
               "train_samples": int(tr.sum()), "val_samples": int(va.sum()), "env": env_info(device)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[fusion] aprendida: val F1 macro {best_f1:.4f} | promedio ponderado (alpha CNN={alpha}): "
          f"{max(scores):.4f}", flush=True)


# ============================================================================ principal
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("cnn", "mlp", "fusion", "all"), default="all")
    ap.add_argument("--epochs-cnn", type=int, default=40)
    ap.add_argument("--patience-cnn", type=int, default=10)
    ap.add_argument("--batch-cnn", type=int, default=128)
    ap.add_argument("--lr-cnn", type=float, default=2e-3)
    ap.add_argument("--epochs-mlp", type=int, default=400)
    ap.add_argument("--patience-mlp", type=int, default=60)
    ap.add_argument("--epochs-fusion", type=int, default=300)
    ap.add_argument("--patience-fusion", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0, help="usar solo N imágenes de train en la CNN (prueba)")
    ap.add_argument("--device", default=None, help="cpu, cuda, 0 ... (por defecto: GPU si hay)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "results/classification/training")
    args = ap.parse_args()

    torch.set_num_threads(args.workers)
    device = pick_device(args.device)
    print(f"Dispositivo: {device} | hilos: {torch.get_num_threads()} | torch {torch.__version__}", flush=True)
    if args.stage in ("cnn", "all"):
        train_cnn(args, device, args.out / "cnn")
    if args.stage in ("mlp", "all"):
        train_mlp(args, device, args.out / "mlp")
    if args.stage in ("fusion", "all"):
        train_fusion(args, device, args.out / "fusion", args.out)


if __name__ == "__main__":
    main()
