"""Definicion de los tres modelos comparados.

1. EmotionCNN: red convolucional construida desde cero, sin pesos preentrenados.
2. ResNet18 con fine-tuning.
3. EfficientNet-B0 con fine-tuning.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from .config import NUM_CLASSES


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Bloque convolucional: dos conv 3x3, BatchNorm, ReLU y un pooling.

    Dos convoluciones 3x3 encadenadas cubren el mismo campo receptivo que una
    5x5 con menos parametros y una no linealidad extra en medio.

    BatchNorm antes de la activacion estabiliza el entrenamiento y permite un
    learning rate mas alto. ReLU es la activacion de las capas ocultas: barata
    y sin saturacion en el lado positivo, que es lo que mata gradientes en
    redes profundas con sigmoide o tanh.
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class EmotionCNN(nn.Module):
    """CNN propia para entradas de 1x48x48.

    Arquitectura: cuatro bloques convolucionales que duplican los canales
    (32, 64, 128, 256) mientras el pooling reduce la resolucion a la mitad
    en cada paso (48 -> 24 -> 12 -> 6 -> 3). Es el patron clasico de ir
    cambiando resolucion espacial por profundidad semantica.

    Cierra con AdaptiveAvgPool en lugar de aplanar el mapa completo: reduce
    drasticamente los parametros del clasificador y hace la red tolerante a
    cambios de resolucion de entrada.

    La ultima capa devuelve logits sin activacion. No lleva softmax porque
    `nn.CrossEntropyLoss` ya aplica log-softmax internamente; ponerlo dos
    veces aplana los gradientes.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(1, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18(num_classes: int = NUM_CLASSES) -> nn.Module:
    """ResNet18 preentrenada en ImageNet, con la cabeza reemplazada.

    Se hace fine-tuning completo en lugar de feature extraction: ImageNet no
    contiene rostros expresivos, de modo que congelar el backbone dejaria
    filtros poco especificos para esta tarea. El learning rate del backbone
    se reduce (ver `param_groups`) para no destruir lo ya aprendido.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_efficientnet_b0(num_classes: int = NUM_CLASSES) -> nn.Module:
    """EfficientNet-B0 preentrenada, con la cabeza reemplazada.

    Se elige como segundo preentrenado porque alcanza precision comparable a
    ResNet18 con menos parametros, lo que permite contrastar no solo exactitud
    sino costo computacional.
    """
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


BUILDERS = {
    "cnn_scratch": (EmotionCNN, "scratch"),
    "resnet18": (build_resnet18, "pretrained"),
    "efficientnet_b0": (build_efficientnet_b0, "pretrained"),
}


def build_model(name: str) -> tuple[nn.Module, str]:
    """Devuelve (modelo, familia) a partir del nombre."""
    if name not in BUILDERS:
        raise ValueError(f"Modelo desconocido: {name}. Opciones: {list(BUILDERS)}")
    builder, family = BUILDERS[name]
    return builder(), family


def param_groups(model: nn.Module, name: str, lr: float, scale: float) -> list[dict]:
    """Grupos de parametros con learning rate diferenciado.

    En los modelos preentrenados la cabeza nueva parte de pesos aleatorios y
    necesita el lr completo, mientras que el backbone ya trae representaciones
    utiles y solo debe ajustarse suavemente. Por eso el backbone recibe una
    fraccion del lr. Para la CNN propia todo se entrena por igual.
    """
    if name == "cnn_scratch":
        return [{"params": model.parameters(), "lr": lr}]

    head_names = ("fc", "classifier")
    head, backbone = [], []
    for n, p in model.named_parameters():
        (head if n.startswith(head_names) else backbone).append(p)

    return [
        {"params": backbone, "lr": lr * scale},
        {"params": head, "lr": lr},
    ]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
