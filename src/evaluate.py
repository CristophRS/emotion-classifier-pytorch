"""Metricas finales y figuras: curvas, classification report y matrices de confusion."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from .config import PATHS, TrainConfig
from .data import build_loaders
from .model import build_model
from .train import get_device


def plot_curves(model_name: str) -> None:
    """Curvas por epoca de costo, accuracy y F1 macro, train frente a validation."""
    data = json.loads((PATHS.assets / f"history_{model_name}.json").read_text(encoding="utf-8"))
    hist = data["history"]
    epochs = [h["epoch"] for h in hist]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, metric, titulo in zip(
        axes,
        ["loss", "accuracy", "f1_macro"],
        ["Costo", "Accuracy", "F1 macro"],
    ):
        ax.plot(epochs, [h["train"][metric] for h in hist], label="Entrenamiento", marker="o", ms=3)
        ax.plot(epochs, [h["val"][metric] for h in hist], label="Validacion", marker="s", ms=3)
        ax.set_title(f"{titulo} por epoca")
        ax.set_xlabel("Epoca")
        ax.set_ylabel(titulo)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(f"Evolucion del entrenamiento: {model_name}", fontsize=13)
    fig.tight_layout()
    out = PATHS.assets / f"curves_{model_name}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Guardado: {out}")


@torch.no_grad()
def collect_predictions(model_name: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Recorre validation con el mejor checkpoint y devuelve etiquetas y predicciones."""
    device = get_device()
    model, family = build_model(model_name)
    ckpt = torch.load(PATHS.checkpoints / f"{model_name}.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    _, val_loader, train_ds = build_loaders(family, TrainConfig(), balanced=False)

    y_true, y_pred = [], []
    for images, labels in val_loader:
        logits = model(images.to(device))
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())

    return np.array(y_true), np.array(y_pred), train_ds.classes


def report(model_name: str) -> dict:
    """Imprime el classification report y devuelve su version en diccionario."""
    y_true, y_pred, classes = collect_predictions(model_name)
    texto = classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0)
    print(f"=== Classification report: {model_name} ===\n{texto}")
    return classification_report(
        y_true, y_pred, target_names=classes, output_dict=True, zero_division=0
    )


def plot_confusion(model_name: str) -> None:
    """Matriz de confusion absoluta y normalizada por fila, ambas con valores."""
    y_true, y_pred, classes = collect_predictions(model_name)

    cm_abs = confusion_matrix(y_true, y_pred)
    cm_norm = confusion_matrix(y_true, y_pred, normalize="true")

    fig, axes = plt.subplots(1, 2, figsize=(17, 7))

    sns.heatmap(
        cm_abs, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=classes, yticklabels=classes, ax=axes[0],
    )
    axes[0].set_title("Matriz de confusion (absoluta)")

    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues", cbar=False, vmin=0, vmax=1,
        xticklabels=classes, yticklabels=classes, ax=axes[1],
    )
    axes[1].set_title("Matriz de confusion (normalizada por fila)")

    for ax in axes:
        ax.set_xlabel("Prediccion")
        ax.set_ylabel("Etiqueta real")
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle(f"Desempeno por clase: {model_name}", fontsize=13)
    fig.tight_layout()
    out = PATHS.assets / f"confusion_{model_name}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Guardado: {out}")


def compare(model_names: list[str]) -> None:
    """Tabla comparativa de los modelos entrenados."""
    filas = []
    for name in model_names:
        path = PATHS.assets / f"history_{name}.json"
        if not path.exists():
            print(f"Falta el historial de {name}, se omite.")
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        ultima = d["history"][d["best_epoch"] - 1]["val"]
        filas.append(
            {
                "modelo": name,
                "parametros": f"{d['params']:,}",
                "accuracy_val": round(ultima["accuracy"], 4),
                "f1_macro_val": round(d["best_f1_macro"], 4),
                "mejor_epoca": d["best_epoch"],
                "minutos": d["minutes"],
            }
        )

    if not filas:
        return

    cols = list(filas[0].keys())
    ancho = {c: max(len(c), *(len(str(f[c])) for f in filas)) for c in cols}
    print(" | ".join(c.ljust(ancho[c]) for c in cols))
    print("-+-".join("-" * ancho[c] for c in cols))
    for f in filas:
        print(" | ".join(str(f[c]).ljust(ancho[c]) for c in cols))
