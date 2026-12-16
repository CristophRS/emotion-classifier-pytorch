"""Bucle de entrenamiento y evaluacion por epoca.

Registra accuracy, F1 macro y costo para entrenamiento y validacion en cada
epoca, que es lo que alimenta las curvas del informe.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import PATHS, TrainConfig
from .data import build_loaders, class_distribution
from .model import build_model, count_parameters, param_groups


def set_seed(seed: int) -> None:
    """Fija las semillas para que la corrida sea reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device) -> dict:
    """Pasada de evaluacion. Devuelve costo, accuracy y F1 macro."""
    model.eval()
    total_loss, y_true, y_pred = 0.0, [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * images.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())

    return {
        "loss": total_loss / len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def train_one_epoch(model, loader, criterion, optimizer, device) -> dict:
    model.train()
    total_loss, y_true, y_pred = 0.0, [], []

    for images, labels in tqdm(loader, leave=False, desc="train"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())

    return {
        "loss": total_loss / len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def fit(model_name: str, cfg: TrainConfig | None = None) -> dict:
    """Entrena un modelo y guarda el mejor checkpoint y su historial.

    El criterio de "mejor" es el F1 macro de validacion, no el accuracy. Con
    clases desbalanceadas el accuracy premia al modelo que acierta las clases
    frecuentes e ignora las raras; el F1 macro pesa las siete por igual.
    """
    cfg = cfg or TrainConfig()
    set_seed(cfg.seed)
    PATHS.ensure()

    device = get_device()
    model, family = build_model(model_name)
    model.to(device)

    train_loader, val_loader, train_ds = build_loaders(family, cfg)

    # Entropia cruzada: la perdida estandar para clasificacion multiclase
    # exclusiva. El suavizado de etiquetas evita que el modelo se vuelva
    # excesivamente confiado, algo frecuente cuando hay expresiones ambiguas
    # entre clases vecinas como miedo y sorpresa.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # AdamW converge rapido sin ajuste fino del lr y desacopla el weight decay
    # de la actualizacion adaptativa, que es el defecto conocido de Adam.
    optimizer = torch.optim.AdamW(
        param_groups(model, model_name, cfg.lr, cfg.backbone_lr_scale),
        weight_decay=cfg.weight_decay,
    )
    # Coseno: baja el lr suavemente hasta casi cero al final del entrenamiento,
    # lo que ayuda a asentar los pesos en el ultimo tramo.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    print(f"Modelo        : {model_name}")
    print(f"Dispositivo   : {device}")
    print(f"Parametros    : {count_parameters(model):,}")
    print(f"Distribucion  : {class_distribution(train_ds)}")

    history: list[dict] = []
    best_f1, best_epoch, epochs_sin_mejora = -1.0, -1, 0
    ckpt_path = PATHS.checkpoints / f"{model_name}.pt"
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history.append({"epoch": epoch, "train": tr, "val": va})
        print(
            f"[{epoch:02d}/{cfg.epochs}] "
            f"train loss {tr['loss']:.4f} acc {tr['accuracy']:.4f} f1 {tr['f1_macro']:.4f} | "
            f"val loss {va['loss']:.4f} acc {va['accuracy']:.4f} f1 {va['f1_macro']:.4f}"
        )

        if va["f1_macro"] > best_f1:
            best_f1, best_epoch, epochs_sin_mejora = va["f1_macro"], epoch, 0
            torch.save({"model": model.state_dict(), "name": model_name}, ckpt_path)
        else:
            epochs_sin_mejora += 1
            if epochs_sin_mejora >= cfg.patience:
                print(f"Early stopping en la epoca {epoch}: {cfg.patience} epocas sin mejora.")
                break

    minutos = (time.time() - t0) / 60
    resultado = {
        "model": model_name,
        "best_f1_macro": best_f1,
        "best_epoch": best_epoch,
        "minutes": round(minutos, 1),
        "params": count_parameters(model),
        "config": asdict(cfg),
        "history": history,
    }

    hist_path = PATHS.assets / f"history_{model_name}.json"
    hist_path.write_text(json.dumps(resultado, indent=2), encoding="utf-8")
    print(f"\nMejor F1 macro: {best_f1:.4f} (epoca {best_epoch}) en {minutos:.1f} min")
    print(f"Checkpoint    : {ckpt_path}")
    print(f"Historial     : {hist_path}")
    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena un clasificador de emociones.")
    parser.add_argument("--model", required=True, choices=["cnn_scratch", "resnet18", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    args = parser.parse_args()

    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    fit(args.model, cfg)


if __name__ == "__main__":
    main()
