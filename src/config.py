"""Configuracion central del proyecto.

Un unico lugar donde viven las rutas, las clases y los hiperparametros,
para que el notebook y los scripts no se contradigan entre si.
"""

from dataclasses import dataclass, field
from pathlib import Path

# Las siete emociones del dataset, en orden fijo.
# El orden importa: define los indices de las clases y, por lo tanto,
# el orden de filas y columnas de la matriz de confusion.
CLASSES = [
    "alegria",
    "disgusto",
    "enojo",
    "miedo",
    "seriedad",
    "sorpresa",
    "tristeza",
]

NUM_CLASSES = len(CLASSES)


@dataclass
class Paths:
    """Rutas del proyecto. Se resuelven relativas a la raiz del repositorio."""

    root: Path = Path(__file__).resolve().parents[1]
    data: Path = field(init=False)
    train: Path = field(init=False)
    val: Path = field(init=False)
    checkpoints: Path = field(init=False)
    assets: Path = field(init=False)
    samples: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data = self.root / "data"
        self.train = self.data / "dataset_emociones" / "train"
        self.val = self.data / "dataset_emociones" / "validation"
        self.checkpoints = self.root / "checkpoints"
        self.assets = self.root / "assets"
        self.samples = self.data / "samples"

    def ensure(self) -> None:
        for p in (self.data, self.checkpoints, self.assets, self.samples):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    """Hiperparametros de entrenamiento.

    Los valores por defecto son los usados para los resultados del README.
    """

    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    # Paciencia del early stopping, en epocas sin mejora de F1 macro en validacion.
    patience: int = 7
    # Fraccion del lr base que se aplica al backbone preentrenado durante el fine-tuning.
    backbone_lr_scale: float = 0.1
    num_workers: int = 2
    seed: int = 42


# Tamano de entrada por familia de modelo.
# La CNN propia trabaja en escala de grises a 48x48, que es la resolucion
# nativa de los datasets faciales tipo FER y basta para la geometria del gesto.
# Los modelos preentrenados de torchvision esperan 224x224 en RGB porque asi
# fueron entrenados en ImageNet; cambiar eso desperdicia el preentrenamiento.
INPUT_SIZE = {
    "scratch": 48,
    "pretrained": 224,
}

# Estadisticas de normalizacion.
# Para la CNN propia, media y desviacion 0.5 centran el rango [0,1] en [-1,1].
# Para los preentrenados se usan las de ImageNet, que es con las que se
# calcularon los pesos originales.
NORM = {
    "scratch": ((0.5,), (0.5,)),
    "pretrained": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}

PATHS = Paths()
