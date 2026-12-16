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

Entrenamiento en Colab sobre GPU Tesla T4, 30 épocas máximo con parada temprana
sobre F1 macro de validación. Conjunto de validación: 3.068 imágenes.

| Modelo | Parámetros | Accuracy (val) | F1 macro (val) | Mejor época | Minutos |
|---|---:|---:|---:|---:|---:|
| `cnn_scratch` | 1.206.439 | 0,8025 | 0,7229 | 28 | 7,1 |
| `resnet18` | 11.180.103 | **0,8478** | 0,7672 | 18 | 24,0 |
| `efficientnet_b0` | 4.016.515 | 0,8400 | **0,7696** | 24 | 34,6 |

### Qué dicen estos números

**La CNN construida desde cero no queda lejos.** Alcanza el 94 % del F1 macro del
mejor modelo usando el **11 % de los parámetros** de ResNet18 y entrenando en una
quinta parte del tiempo. Si el modelo tuviera que correr en un dispositivo con
memoria limitada, esos 4,7 puntos de diferencia probablemente no justificarían
multiplicar por nueve el tamaño de la red.

**EfficientNet-B0 gana por muy poco y cuesta más.** Supera a ResNet18 en F1 macro
por 0,0024, una diferencia que está dentro del ruido entre corridas, pero tarda
44 % más en entrenar. ResNet18 tiene mejor accuracy y mejor relación
resultado-costo.

**El accuracy habría llevado a otra conclusión.** Por accuracy ganaría ResNet18;
por F1 macro, EfficientNet-B0. La diferencia nace del desbalance: el conjunto va
de 1.185 imágenes de `alegria` a 74 de `miedo`, una proporción de 16 a 1.

### Desempeño por clase (mejor modelo, `efficientnet_b0`)

| Clase | Precisión | Recall | F1 | Soporte |
|---|---:|---:|---:|---:|
| alegria | 0,9372 | 0,9190 | 0,9280 | 1185 |
| disgusto | 0,5621 | 0,5375 | **0,5495** | 160 |
| enojo | 0,7485 | 0,7901 | 0,7688 | 162 |
| miedo | 0,8571 | 0,5676 | 0,6829 | 74 |
| seriedad | 0,7963 | 0,8221 | 0,8090 | 680 |
| sorpresa | 0,8617 | 0,8146 | 0,8375 | 329 |
| tristeza | 0,7788 | 0,8473 | 0,8116 | 478 |

**`disgusto` es la clase más difícil**, con 0,55 de F1 frente al 0,93 de
`alegria`. Falla por los dos lados: precisión y recall a la par, lo que indica
que el modelo ni la reconoce bien ni distingue qué le pertenece.

**`miedo` tiene el patrón más revelador: precisión alta (0,857) y recall bajo
(0,568).** Cuando el modelo dice "miedo" suele acertar, pero se le escapa casi la
mitad de los casos reales, que atribuye a otras clases. Es el comportamiento
típico de una clase con pocos ejemplos: el modelo aprende a ser conservador con
ella. Con 74 imágenes de validación contra 1.185 de `alegria`, era previsible.

**Sobreajuste en los preentrenados.** ResNet18 llegó a 0,9997 de accuracy en
entrenamiento frente a 0,8478 en validación. El fine-tuning completo sobre un
dataset de este tamaño memoriza; la parada temprana cortó en la época 25 tras
siete sin mejora, y el mejor punto fue la 18.

Las curvas por época, los classification report completos y las matrices de
confusión absoluta y normalizada se generan en `assets/`.

### Efecto de la detección previa de rostro

> Pendiente: comparación de las predicciones sobre las 12 imágenes nuevas,
> con y sin recorte por Haar Cascade. Las imágenes se dejan en Drive, en
> `emotion-classifier-pytorch/fotos_prueba`.

## Stack

PyTorch · torchvision · scikit-learn · OpenCV · matplotlib · seaborn

---

## Autor

**Cristopher Leonardo Rojas Sánchez** — Ingeniería Mecatrónica, UTEC
[LinkedIn](https://www.linkedin.com/in/cristopher-leonardo-rojas-sanchez)
