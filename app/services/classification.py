"""Clasificador híbrido de expresiones: CNN (píxeles) + MLP (puntos de MediaPipe) + fusión.

Compartido entre scripts/train_classifier.py, scripts/evaluate_models.py y la app, para que
la entrada de cada red se prepare exactamente igual al entrenar y al predecir.

* CNN (ExpressionCNN): recorte facial de 224 px (preprocessing.crop_face_*) -> escala de grises
  -> CNN_SIZE x CNN_SIZE. Se entrena desde cero. Gris porque el conjunto de origen mezcla fotos
  a color y en gris (misma razón que el detector) y porque reduce el cómputo.
* MLP (LandmarkMLP): blendshapes y/o puntos normalizados de face_mesh.py, estandarizados con la
  media y desviación del entrenamiento (guardadas en el checkpoint).
* Fusión (FusionHead): concatena los vectores internos de CNN y MLP (ambas congeladas).
  Si MediaPipe no encuentra la cara, se usa solo la CNN.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CNN_SIZE = 96
MLP_FEATURE_MODES = ("blendshapes", "landmarks", "both")


# --------------------------------------------------------------------- entradas
def cnn_input(crop_bgr: np.ndarray, size: int = CNN_SIZE) -> np.ndarray:
    """Recorte facial BGR (224 px) -> gris uint8 de size x size."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def cnn_tensor(gray_batch: np.ndarray | torch.Tensor) -> torch.Tensor:
    """uint8 (N, H, W) o (N, 1, H, W) -> float normalizado a [-1, 1] con forma (N, 1, H, W)."""
    x = torch.as_tensor(gray_batch)
    if x.ndim == 3:
        x = x.unsqueeze(1)
    return (x.float() / 255.0 - 0.5) / 0.5


def mlp_features(blendshapes: np.ndarray, landmarks_norm: np.ndarray, mode: str) -> np.ndarray:
    """Vector de características de la MLP. blendshapes (N, 52); landmarks_norm (N, 478, 3)."""
    if mode == "blendshapes":
        feats = blendshapes
    elif mode == "landmarks":
        feats = landmarks_norm.reshape(len(landmarks_norm), -1)
    elif mode == "both":
        feats = np.concatenate([blendshapes, landmarks_norm.reshape(len(landmarks_norm), -1)], axis=1)
    else:
        raise ValueError(f"modo de características desconocido: {mode!r}; válidos: {MLP_FEATURE_MODES}")
    return feats.astype(np.float32)


# --------------------------------------------------------------------- modelos
def _conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ExpressionCNN(nn.Module):
    """CNN tipo VGG con BatchNorm, entrenada desde cero. 96 px -> 48 -> 24 -> 12 -> 6 -> vector de 256."""

    def __init__(self, n_classes: int = len(CLASSES), in_channels: int = 1, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            _conv(in_channels, 32), nn.MaxPool2d(2),
            _conv(32, 64), _conv(64, 64), nn.MaxPool2d(2),
            _conv(64, 128), _conv(128, 128), nn.MaxPool2d(2),
            _conv(128, 256), _conv(256, 256), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.embed_dim = 256
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        f = self.features(x)
        out = self.head(f)
        return (out, f) if return_features else out


class LandmarkMLP(nn.Module):
    """MLP sobre características geométricas estandarizadas -> vector de 128 -> clases."""

    def __init__(self, in_dim: int, n_classes: int = len(CLASSES), hidden: int = 256, embed: int = 128,
                 dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, embed), nn.BatchNorm1d(embed), nn.ReLU(inplace=True),
        )
        self.embed_dim = embed
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed, n_classes))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        f = self.features(x)
        out = self.head(f)
        return (out, f) if return_features else out


class FusionHead(nn.Module):
    """Capa de fusión: [vector CNN, vector MLP] -> clases. CNN y MLP quedan congeladas."""

    def __init__(self, cnn_dim: int, mlp_dim: int, n_classes: int = len(CLASSES), hidden: int = 128,
                 dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(cnn_dim + mlp_dim), nn.Dropout(dropout),
            nn.Linear(cnn_dim + mlp_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, cnn_feat: torch.Tensor, mlp_feat: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([cnn_feat, mlp_feat], dim=1))


MODEL_TYPES = {"ExpressionCNN": ExpressionCNN, "LandmarkMLP": LandmarkMLP, "FusionHead": FusionHead}


# --------------------------------------------------------------------- guardar / cargar
def save_checkpoint(path: str | Path, model: nn.Module, kwargs: dict, config: dict) -> None:
    """Guarda pesos + cómo reconstruir el modelo + configuración de entrada (p. ej. media/desv. de la MLP)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_type": type(model).__name__, "kwargs": kwargs, "config": config,
                "classes": CLASSES, "state_dict": model.state_dict()}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    if ckpt.get("classes") != CLASSES:
        raise ValueError(f"{path}: clases distintas a las del proyecto: {ckpt.get('classes')}")
    model = MODEL_TYPES[ckpt["model_type"]](**ckpt["kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["config"]


# --------------------------------------------------------------------- métricas (sin dependencias extra)
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int = len(CLASSES)) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def metrics_from_cm(cm: np.ndarray) -> dict:
    """Exactitud, F1 macro y precisión/recall/F1 por clase (filas = verdad, columnas = predicción)."""
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp),
                   where=(precision + recall) > 0)
    return {
        "n": int(cm.sum()),
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1.mean()),
        "per_class": {c: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                      for c, p, r, f, s in zip(CLASSES, precision, recall, f1, cm.sum(1))},
    }


def classification_metrics(y_true, y_pred) -> dict:
    return metrics_from_cm(confusion_matrix(y_true, y_pred))


# --------------------------------------------------------------------- predicción (app)
CLASSIFIER_MODES = ("fusion", "promedio", "cnn", "mlp")


class ExpressionClassifier:
    """Carga CNN, MLP y fusión entrenadas y predice la expresión de UN recorte facial.

    mode (se puede elegir en cada predicción):
      fusion    capa de fusión aprendida (modelo híbrido del proyecto)
      promedio  promedio ponderado de probabilidades CNN/MLP (peso elegido en val)
      cnn       solo la CNN (píxeles)
      mlp       solo la MLP (puntos faciales de MediaPipe)
    Si el modo necesita la MLP y esta falta o MediaPipe no encontró la cara, se usa la CNN (respaldo).
    Además de la decisión del modo elegido, devuelve la de cada modelo disponible en "by_model",
    para comparar CNN, MLP, fusión y promedio sobre el mismo rostro.
    """

    def __init__(self, cnn_path: str | Path, mlp_path: str | Path | None = None,
                 fusion_path: str | Path | None = None, mode: str = "fusion", device: str = "cpu"):
        self._check_mode(mode)
        self.device = torch.device(device)
        self.mode = mode
        self.cnn, self.cnn_cfg = load_checkpoint(cnn_path, self.device)
        self.mlp = self.mlp_cfg = self.fusion = self.fusion_cfg = None
        if mlp_path and Path(mlp_path).is_file():
            self.mlp, self.mlp_cfg = load_checkpoint(mlp_path, self.device)
            self.mean = np.asarray(self.mlp_cfg["mean"], dtype=np.float32)
            self.std = np.asarray(self.mlp_cfg["std"], dtype=np.float32)
        if fusion_path and Path(fusion_path).is_file():
            self.fusion, self.fusion_cfg = load_checkpoint(fusion_path, self.device)

    @staticmethod
    def _check_mode(mode: str) -> None:
        if mode not in CLASSIFIER_MODES:
            raise ValueError(f"modo desconocido {mode!r}; válidos: {CLASSIFIER_MODES}")

    @property
    def available_modes(self) -> list[str]:
        modes = ["cnn"]
        if self.mlp is not None:
            modes.append("mlp")
            if self.fusion is not None:
                modes += ["fusion", "promedio"]
        return modes

    @property
    def uses_landmarks(self) -> bool:
        return self.mlp is not None

    @staticmethod
    def _summary(probs: np.ndarray) -> dict:
        k = int(np.argmax(probs))
        return {"expression": CLASSES[k], "confidence": float(probs[k])}

    @torch.no_grad()
    def predict(self, crop_bgr: np.ndarray, landmarks: dict | None = None, mode: str | None = None) -> dict:
        """crop_bgr: recorte de 224 px (preprocessing.crop_face_xyxy). landmarks: salida de
        face_mesh.detect_landmarks sobre ese mismo recorte, o None."""
        mode = mode or self.mode
        self._check_mode(mode)
        size = int(self.cnn_cfg.get("size", CNN_SIZE))
        x = cnn_tensor(cnn_input(crop_bgr, size)[None]).to(self.device)
        cnn_logits, cnn_feat = self.cnn(x, return_features=True)
        outputs = {"cnn": cnn_logits.softmax(1)[0].cpu().numpy()}
        if landmarks is not None and self.mlp is not None:
            feats = mlp_features(landmarks["blendshapes"][None], landmarks["norm"][None], self.mlp_cfg["features"])
            xm = torch.from_numpy((feats - self.mean) / self.std).to(self.device)
            mlp_logits, mlp_feat = self.mlp(xm, return_features=True)
            outputs["mlp"] = mlp_logits.softmax(1)[0].cpu().numpy()
            if self.fusion is not None:
                outputs["fusion"] = self.fusion(cnn_feat, mlp_feat).softmax(1)[0].cpu().numpy()
                a = float(self.fusion_cfg["late_fusion_alpha_cnn"])
                outputs["promedio"] = a * outputs["cnn"] + (1 - a) * outputs["mlp"]
        source = mode if mode in outputs else "cnn"
        probs = outputs[source]
        return {**self._summary(probs), "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
                "source": source, "by_model": {k: self._summary(v) for k, v in outputs.items()}}
