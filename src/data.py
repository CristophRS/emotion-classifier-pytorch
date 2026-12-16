"""Carga y preprocesamiento del dataset de emociones.

El criterio de preprocesamiento esta documentado en `build_transforms`:
cada transformacion elegida responde a una propiedad del problema, no se
aplican todas las disponibles por inercia.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

from .config import INPUT_SIZE, NORM, PATHS, TrainConfig

Family = Literal["scratch", "pretrained"]


def build_transforms(family: Family, train: bool) -> transforms.Compose:
    """Devuelve el pipeline de transformaciones.

    Decisiones de preprocesamiento y por que:

    - Escala de grises para la CNN propia. La emocion vive en la geometria y la
      textura del rostro (cejas, comisuras, arrugas), no en el color. Pasar a un
      canal reduce parametros sin perder senal util. Los preentrenados se dejan
      en tres canales porque sus pesos de ImageNet esperan RGB.

    - Redimension cuadrada. Las imagenes llegan con relaciones de aspecto
      distintas; se fuerza un cuadrado para que la red reciba siempre la misma
      geometria y no aprenda del encuadre.

    - Reflejo horizontal (solo en entrenamiento). Un rostro reflejado sigue
      expresando la misma emocion, asi que duplica datos sin introducir ruido.

    - Rotacion de +/-10 grados. Cubre la inclinacion natural de la cabeza. Se
      mantiene pequena a proposito: una rotacion grande produce poses que no
      aparecen en el uso real y degrada en lugar de ayudar.

    - Jitter suave de brillo y contraste. La iluminacion varia entre camaras y
      ambientes, y es la fuente de variabilidad mas comun en fotos reales.

    Transformaciones descartadas y por que:

    - Reflejo vertical: produce rostros invertidos, que no existen en el dominio.
    - Saturacion y tono: irrelevantes en escala de grises.
    - Recortes agresivos: pueden eliminar boca o cejas, que son precisamente
      las regiones que portan la senal.
    """
    size = INPUT_SIZE[family]
    mean, std = NORM[family]
    channels = 1 if family == "scratch" else 3

    steps: list = [transforms.Grayscale(num_output_channels=channels)]

    if train:
        steps += [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    else:
        steps += [transforms.Resize((size, size))]

    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


def build_datasets(family: Family) -> tuple[datasets.ImageFolder, datasets.ImageFolder]:
    """Carga train y validation como ImageFolder.

    ImageFolder toma el nombre de cada subcarpeta como clase y las ordena
    alfabeticamente, que es el mismo orden declarado en config.CLASSES.
    """
    train_ds = datasets.ImageFolder(PATHS.train, transform=build_transforms(family, train=True))
    val_ds = datasets.ImageFolder(PATHS.val, transform=build_transforms(family, train=False))
    return train_ds, val_ds


def class_distribution(ds: datasets.ImageFolder) -> dict[str, int]:
    counts = Counter(ds.targets)
    return {ds.classes[i]: counts[i] for i in range(len(ds.classes))}


def _balanced_sampler(ds: datasets.ImageFolder) -> WeightedRandomSampler:
    """Compensa el desbalance de clases muestreando con pesos inversos.

    En este dataset `disgusto` esta muy por debajo del resto. Sin compensar,
    el modelo aprende a ignorarla: sube el accuracy global y hunde el F1 macro,
    que es justamente la metrica que mide si todas las clases se aprenden.
    """
    counts = Counter(ds.targets)
    weights = [1.0 / counts[t] for t in ds.targets]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def build_loaders(
    family: Family,
    cfg: TrainConfig,
    balanced: bool = True,
) -> tuple[DataLoader, DataLoader, datasets.ImageFolder]:
    train_ds, val_ds = build_datasets(family)

    sampler = _balanced_sampler(train_ds) if balanced else None
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, train_ds
