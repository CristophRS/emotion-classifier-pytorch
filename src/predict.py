"""Inferencia sobre imagenes nuevas, con y sin deteccion previa de rostro.

Compara dos escenarios:
  1. La imagen completa entra directo al modelo.
  2. La imagen pasa primero por Haar Cascade, que recorta el rostro, y recien
     entonces entra al modelo.

El segundo escenario existe porque el modelo se entreno con rostros encuadrados.
Una foto con fondo, cuerpo y varias personas no se parece a lo que vio en
entrenamiento, y el recorte elimina ese desajuste de dominio.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import INPUT_SIZE, PATHS
from .data import build_transforms
from .model import build_model
from .train import get_device

_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def load_model(model_name: str):
    device = get_device()
    model, family = build_model(model_name)
    ckpt = torch.load(PATHS.checkpoints / f"{model_name}.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, family, device


def detect_face(image_bgr: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 6):
    """Detecta el rostro y lo recorta en relacion de aspecto 1:1.

    Se fuerza el cuadrado alrededor del centro del rostro para que el recorte
    tenga la misma geometria que las imagenes de entrenamiento. Si se recortara
    el rectangulo crudo de Haar, el posterior Resize deformaria la cara.

    scale_factor y min_neighbors se exponen porque son el compromiso clasico
    del detector: bajarlos encuentra mas rostros pero genera falsos positivos.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = _CASCADE.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors)
    if len(faces) == 0:
        return None, None

    # Si hay varios, se toma el mas grande: suele ser el sujeto principal.
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cx, cy = x + w // 2, y + h // 2
    half = max(w, h) // 2

    x1, y1 = max(cx - half, 0), max(cy - half, 0)
    x2, y2 = min(cx + half, image_bgr.shape[1]), min(cy + half, image_bgr.shape[0])

    boxed = image_bgr.copy()
    cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return image_bgr[y1:y2, x1:x2], boxed


@torch.no_grad()
def predict_pil(model, family: str, device, pil_image: Image.Image, classes: list[str]):
    """Devuelve (clase_ganadora, scores, tensor_preprocesado).

    Se aplican exactamente las transformaciones de validacion, no las de
    entrenamiento: en inferencia no se aumenta la imagen.
    """
    tf = build_transforms(family, train=False)
    tensor = tf(pil_image)
    logits = model(tensor.unsqueeze(0).to(device))
    probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    return classes[int(probs.argmax())], probs, tensor


def _to_display(tensor: torch.Tensor) -> np.ndarray:
    """Deshace la normalizacion para poder mostrar el tensor preprocesado."""
    arr = tensor.clone()
    arr = arr - arr.min()
    arr = arr / (arr.max() + 1e-8)
    arr = arr.permute(1, 2, 0).numpy()
    return arr.squeeze() if arr.shape[2] == 1 else arr


def run_on_folder(
    model_name: str,
    classes: list[str],
    folder: Path | None = None,
    use_cascade: bool = True,
) -> list[dict]:
    """Procesa todas las imagenes de una carpeta y muestra el detalle de cada una."""
    folder = folder or PATHS.samples
    model, family, device = load_model(model_name)

    paths = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not paths:
        print(f"No hay imagenes en {folder}")
        return []

    resultados = []
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"No se pudo leer {path.name}")
            continue

        original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        recorte_rgb, boxed = None, None

        if use_cascade:
            recorte, boxed_bgr = detect_face(bgr)
            if recorte is None:
                print(f"{path.name}: Haar Cascade no detecto rostro, se usa la imagen completa.")
            else:
                recorte_rgb = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
                boxed = cv2.cvtColor(boxed_bgr, cv2.COLOR_BGR2RGB)

        entrada = Image.fromarray(recorte_rgb if recorte_rgb is not None else original_rgb)
        clase, probs, tensor = predict_pil(model, family, device, entrada, classes)

        n_paneles = 3 if recorte_rgb is None else 4
        fig, axes = plt.subplots(1, n_paneles, figsize=(4 * n_paneles, 4))

        axes[0].imshow(original_rgb if boxed is None else boxed)
        axes[0].set_title("Original" if boxed is None else "Deteccion Haar")

        idx = 1
        if recorte_rgb is not None:
            axes[idx].imshow(recorte_rgb)
            axes[idx].set_title("Rostro recortado 1:1")
            idx += 1

        axes[idx].imshow(_to_display(tensor), cmap="gray")
        axes[idx].set_title(f"Preprocesada {INPUT_SIZE[family]}px")
        idx += 1

        orden = np.argsort(probs)[::-1]
        axes[idx].barh([classes[i] for i in orden][::-1], probs[orden][::-1])
        axes[idx].set_xlim(0, 1)
        axes[idx].set_title(f"Prediccion: {clase} ({probs.max():.1%})")

        for ax in axes[:-1]:
            ax.axis("off")

        fig.suptitle(path.name, fontsize=11)
        fig.tight_layout()
        plt.show()

        resultados.append(
            {
                "archivo": path.name,
                "prediccion": clase,
                "confianza": float(probs.max()),
                "rostro_detectado": recorte_rgb is not None,
                "scores": {c: float(p) for c, p in zip(classes, probs)},
            }
        )

    return resultados


def compare_pipelines(model_name: str, classes: list[str], folder: Path | None = None) -> None:
    """Contrasta el acierto con y sin recorte previo de Haar Cascade."""
    folder = folder or PATHS.samples
    sin = run_on_folder(model_name, classes, folder, use_cascade=False)
    con = run_on_folder(model_name, classes, folder, use_cascade=True)

    print(f"\n{'archivo':<28} {'sin recorte':<16} {'con recorte':<16} cambio")
    print("-" * 74)
    for a, b in zip(sin, con):
        cambio = "igual" if a["prediccion"] == b["prediccion"] else "CAMBIO"
        print(
            f"{a['archivo']:<28} "
            f"{a['prediccion']} ({a['confianza']:.0%})".ljust(16) + " "
            f"{b['prediccion']} ({b['confianza']:.0%})".ljust(16) + f" {cambio}"
        )
