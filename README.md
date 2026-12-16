# Clasificador de emociones faciales con PyTorch

Comparación de tres arquitecturas de redes neuronales convolucionales para
clasificar siete emociones básicas a partir de imágenes de rostros:
**alegría, disgusto, enojo, miedo, seriedad, sorpresa y tristeza**.

El proyecto contrasta una CNN construida desde cero contra dos modelos
preentrenados en ImageNet, y evalúa qué cambia cuando se antepone un detector
de rostros al clasificador.

---

## Qué resuelve

Un clasificador entrenado con rostros recortados y centrados funciona bien
sobre su dataset y se cae con fotos reales, donde hay fondo, cuerpo y a veces
varias personas. Este proyecto mide ese salto: evalúa los modelos sobre el
conjunto de validación y después sobre imágenes nuevas, con y sin un paso previo
de detección de rostro mediante Haar Cascade.

---

## Modelos comparados

| Modelo | Origen | Entrada | Estrategia |
|---|---|---|---|
| `cnn_scratch` | Arquitectura propia, sin pesos preentrenados | 1×48×48, escala de grises | Entrenamiento completo |
| `resnet18` | ImageNet | 3×224×224 | Fine-tuning con learning rate diferenciado |
| `efficientnet_b0` | ImageNet | 3×224×224 | Fine-tuning con learning rate diferenciado |

La CNN propia son cuatro bloques convolucionales que duplican canales
(32 → 64 → 128 → 256) mientras el pooling reduce la resolución a la mitad en
cada paso, y cierra con `AdaptiveAvgPool` en vez de aplanar el mapa completo.

En los preentrenados se hace fine-tuning y no extracción de características:
ImageNet no contiene rostros expresivos, así que congelar el backbone dejaría
filtros poco específicos para esta tarea. El backbone recibe una fracción del
learning rate de la cabeza nueva, para ajustarlo sin destruir lo aprendido.

---

## Decisiones de diseño

**Métrica principal: F1 macro, no accuracy.** Las clases están desbalanceadas.
El accuracy premia al modelo que acierta las clases frecuentes e ignora las
raras; el F1 macro pesa las siete por igual. Es el criterio con el que se
selecciona el mejor checkpoint.

**Muestreo compensado.** El `WeightedRandomSampler` corrige el desbalance en el
entrenamiento. Sin él, la clase minoritaria se vuelve invisible para el modelo.

**Preprocesamiento elegido, no exhaustivo.** Cada transformación responde a una
propiedad del problema:

| Transformación | Por qué |
|---|---|
| Escala de grises (CNN propia) | La emoción vive en la geometría y la textura del rostro, no en el color |
| Reflejo horizontal | Un rostro reflejado expresa la misma emoción: duplica datos sin añadir ruido |
| Rotación ±10° | Cubre la inclinación natural de la cabeza, sin inventar poses irreales |
| Jitter de brillo y contraste | La iluminación es la fuente de variabilidad más común en fotos reales |

Descartadas a propósito: reflejo vertical (produce rostros invertidos, que no
existen en el dominio), saturación y tono (irrelevantes en escala de grises) y
recortes agresivos (pueden eliminar boca o cejas, justo donde está la señal).

**AdamW con decaimiento coseno y parada temprana** sobre F1 macro de validación.

---

## Estructura

```
.
├── notebooks/
│   └── emotion_classifier.ipynb   Flujo completo, listo para Colab con GPU
├── src/
│   ├── config.py      Rutas, clases, hiperparámetros
│   ├── data.py        Transformaciones, datasets y loaders
│   ├── model.py       Las tres arquitecturas
│   ├── train.py       Bucle de entrenamiento y métricas por época
│   ├── evaluate.py    Curvas, classification report, matrices de confusión
│   └── predict.py     Inferencia e integración con Haar Cascade
├── assets/            Figuras e historiales generados
├── requirements.txt
└── .gitignore
```

Los datos y los checkpoints están en `.gitignore`: el repositorio contiene
código y resultados, no archivos pesados.

---

## Cómo ejecutarlo

### Colab (recomendado)

Abrir `notebooks/emotion_classifier.ipynb`, activar GPU en
`Entorno de ejecución → Cambiar tipo de entorno → T4` y ejecutar en orden.
El notebook clona el repositorio, instala dependencias y descarga el dataset.

### Local

```bash
git clone https://github.com/CristophRS/emotion-classifier-pytorch.git
cd emotion-classifier-pytorch
pip install -r requirements.txt

python -m src.train --model cnn_scratch
python -m src.train --model resnet18
python -m src.train --model efficientnet_b0
```

---

## Resultados

> Pendiente de completar tras ejecutar el notebook.

| Modelo | Parámetros | Accuracy (val) | F1 macro (val) | Mejor época | Minutos |
|---|---|---|---|---|---|
| `cnn_scratch` | — | — | — | — | — |
| `resnet18` | — | — | — | — | — |
| `efficientnet_b0` | — | — | — | — | — |

Las curvas por época, los classification report y las matrices de confusión
se generan en `assets/`.

### Efecto de la detección previa de rostro

> Pendiente: comparación de las predicciones sobre las 12 imágenes nuevas,
> con y sin recorte por Haar Cascade.

---

## Stack

PyTorch · torchvision · scikit-learn · OpenCV · matplotlib · seaborn

---

## Autor

**Cristopher Leonardo Rojas Sánchez** — Ingeniería Mecatrónica, UTEC
[LinkedIn](https://www.linkedin.com/in/cristopher-leonardo-rojas-sanchez)
