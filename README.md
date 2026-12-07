# Detección de rostros y clasificación de expresiones faciales

Sistema que **localiza los rostros** de una imagen o del video de la cámara web y **estima la expresión
facial** de cada uno. Incluye una aplicación web lista para usar, los modelos ya entrenados y todo el
código para preparar los datos y volver a entrenar.

- **Detector de rostros:** YOLO11n entrenado desde cero (también se incluye YOLO26n para comparar).
- **Clasificador híbrido de expresiones:**
  - una **CNN** que mira el recorte del rostro;
  - una **MLP** que usa los puntos faciales de **MediaPipe Face Mesh**;
  - ambas se combinan por promedio de probabilidades (modo por defecto) o con una capa de fusión entrenada.
- **7 expresiones:** enojo, disgusto, miedo, alegría, neutral, tristeza y sorpresa.
- **App web** (FastAPI + HTML/JS): analiza imágenes y la cámara web en tiempo real, sin GPU.

> Las expresiones faciales son señales visibles, no una medida directa de lo que siente una persona.
> Úsalo como herramienta de apoyo o de estudio, no para sacar conclusiones sobre personas concretas.

---

## Contenido

1. [Inicio rápido](#inicio-rápido)
2. [Uso de la aplicación](#uso-de-la-aplicación)
3. [API](#api)
4. [Cómo funciona](#cómo-funciona)
5. [Estructura del proyecto](#estructura-del-proyecto)
6. [Entrenar los modelos](#entrenar-los-modelos)
7. [Entrenar en un clúster con SLURM](#entrenar-en-un-clúster-con-slurm)
8. [Datos](#datos)
9. [Resultados](#resultados)
10. [Limitaciones](#limitaciones)
11. [Créditos y referencias](#créditos-y-referencias)

---

## Inicio rápido

Requisitos: **Python 3.12** y Git. No hace falta GPU.

```bash
git clone https://github.com/nehemiasenoc-tech/facial-expression-detection.git
cd facial-expression-detection
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-app.txt
uvicorn app.main:app
```

En Windows, el entorno se activa con `.venv\Scripts\activate`.

Abre **http://127.0.0.1:8000** en el navegador. Los modelos entrenados ya vienen en `models/`, así
que la app funciona sin entrenar nada. La primera vez tarda unos segundos en cargarlos.

---

## Uso de la aplicación

1. **Sube una imagen** (JPG, PNG, WEBP o BMP, hasta 15 MB): con el botón, arrastrándola o pegándola
   con Ctrl+V. O pulsa **Usar cámara web**.
2. Elige las opciones:

   | Opción | Valores |
   |---|---|
   | **Tarea** | *Completo* (detección + expresión), *Solo detección* o *Solo clasificación* (la imagen entera se toma como un rostro; útil con fotos ya recortadas) |
   | **Detector** | YOLO11n o YOLO26n |
   | **Clasificador** | *Promedio CNN + MLP* (por defecto), *Fusión CNN + MLP*, *Solo CNN* o *Solo MLP* |
   | **Umbral** | Confianza mínima del detector, de 0,05 a 0,95 (empieza en 0,5) |
   | **Comparar todos los modelos** | Muestra en cada rostro lo que decide cada clasificador |

3. Cada rostro aparece con su caja de color y su expresión, y debajo una tarjeta con las
   probabilidades de las 7 clases. El resultado se puede **descargar como PNG**.

**Cámara web.** El navegador pide permiso (funciona en `127.0.0.1` o `localhost`).
- Las cajas se dibujan sobre el video, junto con los fotogramas analizados por segundo y la latencia.
- Con **Suavizado temporal**, cada rostro se sigue entre fotogramas y sus probabilidades se promedian,
  para que la expresión no salte de un fotograma a otro.
- **Capturar** descarga el fotograma anotado. Al detener la cámara, el último fotograma queda como
  imagen para seguir analizándolo.
- En una laptop con CPU Intel Core i7 y un rostro analiza unos 20 fotogramas por segundo.

Nada se guarda: las imágenes y los fotogramas se procesan en memoria.

**Variables de entorno opcionales:**

| Variable | Para qué | Ejemplo |
|---|---|---|
| `CLASSIFIER_MODE` | Modo inicial del clasificador (`promedio`, `fusion`, `cnn`, `mlp`) | `CLASSIFIER_MODE=cnn uvicorn app.main:app` |
| `DETECTOR_DIR` | Detector elegido por defecto | `DETECTOR_DIR=models/yolo26n_face` |
| `CLASSIFIER_DIR` | Usar una carpeta de entrenamiento (`cnn/`, `mlp/`, `fusion/`) sin copiarla a `models/` | `CLASSIFIER_DIR=results/classification/training` |
| `DEVICE` | `cpu` (por defecto) o `cuda` | `DEVICE=cuda` |

Si falta algún modelo, la app arranca igual con lo que haya (por ejemplo, solo detección) y lo avisa.

---

## API

La documentación interactiva está en **http://127.0.0.1:8000/docs**.

| Ruta | Uso |
|---|---|
| `POST /api/predict` | Formulario con `image`, `confidence` (0,05-0,95), `task` (`completo`, `deteccion`, `clasificacion`), `detector` (carpeta de `models/`) y `mode` (`promedio`, `fusion`, `cnn`, `mlp`) |
| `GET /api/models` | Modelos cargados, detectores y modos disponibles, y nombres de las clases |

```bash
curl -F image=@foto.jpg -F mode=promedio http://127.0.0.1:8000/api/predict
```

La respuesta trae, **por cada rostro**: la caja en píxeles, la confianza de detección, la expresión,
las probabilidades de las 7 clases, el modelo que decidió, si MediaPipe encontró los puntos y la
decisión de cada clasificador. También incluye un resumen de expresiones y los tiempos de cada etapa.

Errores: `415` formato no admitido, `413` archivo demasiado grande, `400` imagen ilegible, `422`
parámetros inválidos y `503` modelo no cargado.

---

## Cómo funciona

```
 imagen o fotograma
        │
        ▼
 ┌──────────────────────────┐
 │ YOLO (en escala de gris) │  localiza los rostros y quita cajas anidadas
 └────────────┬─────────────┘
              │  por cada rostro
              ▼
 ┌──────────────────────────┐
 │ recorte cuadrado 224 px  │  margen 15 %, borde replicado, a color
 └──────┬────────────┬──────┘
        │            │
        ▼            ▼
 ┌────────────┐ ┌──────────────────────┐
 │ CNN        │ │ MediaPipe Face Mesh  │  478 puntos + 52 coeficientes de expresión
 │ gris 96 px │ └──────────┬───────────┘
 └─────┬──────┘            ▼
       │            ┌──────────────┐
       │            │ MLP          │
       │            └──────┬───────┘
       ▼                   ▼
 ┌─────────────────────────────────┐
 │ promedio ponderado o fusión     │  si MediaPipe no ve la cara, decide solo la CNN
 └────────────────┬────────────────┘
                  ▼
     expresión + probabilidades de las 7 clases
```

| Modelo | Entrada | Arquitectura | Entrenado con |
|---|---|---|---|
| **YOLO11n / YOLO26n** | imagen en gris (3 canales), 640 px | Ultralytics, desde cero | 394 imágenes, 1 clase `face` |
| **CNN** | recorte en gris, 96×96 | tipo VGG con BatchNorm (≈1,2 M parámetros), desde cero | 61 871 recortes |
| **MLP** | puntos normalizados + blendshapes | 2 capas ocultas (256 → 128) | 883 imágenes revisadas a mano |
| **Fusión** | vectores internos de la CNN (256) y la MLP (128) | LayerNorm + 1 capa oculta | 883 imágenes revisadas a mano |

**Regla del código:** el recorte, la conversión a gris y la normalización de los puntos están escritos
**una sola vez** en `app/services/`. Los scripts de entrenamiento y la app importan esas mismas
funciones, así que la app procesa los rostros exactamente igual que en el entrenamiento.

---

## Estructura del proyecto

```
facial-expression-detection/
├── app/                          API FastAPI
│   ├── main.py                   arranque y carga de modelos
│   ├── config.py                 rutas y opciones (variables de entorno)
│   ├── controllers/              rutas /api/predict y /api/models
│   ├── schemas/                  formato de las respuestas
│   └── services/                 lógica compartida con scripts/
│       ├── preprocessing.py      recorte del rostro y conversión a gris
│       ├── detection.py          detector YOLO y supresión de cajas anidadas
│       ├── face_mesh.py          MediaPipe y normalización de puntos
│       ├── classification.py     CNN, MLP y fusión
│       └── inference.py          flujo completo por imagen
├── frontend/                     página web (HTML, CSS y JS sin dependencias)
├── scripts/                      preparación de datos, entrenamiento y evaluación
├── hpc/                          trabajos SLURM para entrenar en un clúster
├── data/
│   ├── raw/labelstudio_detection/  etiquetas originales de Label Studio
│   ├── detection/                dataset YOLO: etiquetas, división y data.yaml
│   ├── classification/           división, manifest y recortes (los recortes no se incluyen)
│   └── landmarks/                índice y resumen de los puntos de MediaPipe
├── models/                       modelos entrenados que usa la app
│   ├── yolo11n_face/             detector principal
│   ├── yolo26n_face/             detector de comparación
│   ├── face_landmarker/          modelo de MediaPipe
│   ├── cnn_expression/
│   ├── mlp_landmarks/
│   └── fusion/
├── results/                      métricas, gráficas y auditorías de datos
├── logs/                         registros de los entrenamientos
├── requirements.txt              dependencias para entrenar
└── requirements-app.txt          dependencias para la app (incluye las anteriores)
```

---

## Entrenar los modelos

Los modelos ya están entrenados. Esta sección es para quien quiera **reproducir** el entrenamiento o
entrenar con **sus propios datos**. Ejecuta todo desde la raíz del proyecto; cada script tiene
`--help`.

| Orden | Script | Qué hace |
|---|---|---|
| 1 | `audit_detection.py` | Busca duplicados y fotos emparentadas, y propone una división sin fuga |
| 2 | `prepare_detection.py` | Genera `data/detection/` en gris desde la exportación de Label Studio |
| 3 | `train_yolo.py` | Entrena YOLO11n (o YOLO26n con `--arch yolo26n`) y lo evalúa en test |
| 4 | `audit_classification.py` | Duplicados y división del conjunto de expresiones |
| 5 | `prepare_classification.py` | Genera los recortes de 224 px en `data/classification/` |
| 6 | `extract_landmarks.py` | Extrae puntos y blendshapes con MediaPipe en `data/landmarks/` |
| 7 | `train_classifier.py` | Entrena la CNN, la MLP y la fusión, por etapas (`--stage`) |
| 8 | `evaluate_models.py` | Compara las variantes en val y test (F1, IC 95 %, matrices de confusión) |
| 9 | `paired_bootstrap.py` | Comprueba si las diferencias de F1 entre variantes son significativas |
| — | `check_mediapipe_margin.py` | Experimento con el que se eligió el margen del recorte |

**Detector:**

```bash
python scripts/prepare_detection.py
python scripts/train_yolo.py --device cpu
python scripts/train_yolo.py --arch yolo26n --device 0
```

**Clasificador** (`--archive` y `--reviewed` son las carpetas de los conjuntos de imágenes; ver [Datos](#datos)):

```bash
python scripts/audit_classification.py --archive <dataset_publico> --reviewed <imagenes_revisadas>
python scripts/prepare_classification.py --archive <dataset_publico> --reviewed <imagenes_revisadas>
python scripts/extract_landmarks.py
python scripts/train_classifier.py
python scripts/evaluate_models.py
python scripts/paired_bootstrap.py
```

Para usar los modelos nuevos en la app, copia cada `best.pt` a su carpeta de `models/`:

```bash
cp results/detection/training/yolo11n_face/weights/best.pt models/yolo11n_face/
cp results/classification/training/cnn/best.pt models/cnn_expression/
cp results/classification/training/mlp/best.pt models/mlp_landmarks/
cp results/classification/training/fusion/best.pt models/fusion/
```

Un detector nuevo solo necesita su carpeta en `models/` con `best.pt` y `preprocessing.json` (puedes
copiar el de `yolo11n_face/`): la app lo detecta y lo ofrece en la lista.

---

## Entrenar en un clúster con SLURM

Los scripts de `hpc/` envían el entrenamiento a un clúster con SLURM. Están configurados para un
clúster con particiones `gpu` (NVIDIA L4) e `intel` (solo CPU) y el módulo `Python/3.12.7`; revisa las
líneas `#SBATCH` y `module load` y ajústalas a tu clúster.

**1. Subir el proyecto** (desde tu equipo; `usuario@servidor` es tu acceso al clúster):

```bash
ssh usuario@servidor "mkdir -p facial_expression_project/data facial_expression_project/models facial_expression_project/logs"
scp -r app scripts hpc requirements.txt usuario@servidor:facial_expression_project/
scp -r models/yolo11n_face usuario@servidor:facial_expression_project/models/
scp -r data/detection data/classification data/landmarks usuario@servidor:facial_expression_project/data/
```

**2. Crear el entorno** (en el clúster, una sola vez). `module load` debe ir antes de crear el venv:

```bash
cd ~/facial_expression_project
module load Python/3.12.7
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**3. Enviar los trabajos.** Por defecto van a la GPU; añadiendo `-p intel --gres=none -c 32` van a CPU:

```bash
sbatch hpc/train_yolo.sh
ARCH=yolo26n sbatch -J yolo26_face hpc/train_yolo.sh
sbatch hpc/train_classifier.sh
sbatch -p intel --gres=none -c 32 -t 12:00:00 hpc/train_yolo.sh
sbatch hpc/evaluate_yolo.sh
```

Parámetros sin editar los scripts: `EPOCHS`, `PATIENCE`, `ARCH` (detector) y `STAGE` (`all`, `cnn`,
`mlp`, `fusion` o `eval`) para el clasificador.

**4. Seguir los trabajos:**

```bash
squeue -u $USER
sinfo
tail -f logs/yolo_face_<id>.out
scancel <id>
```

`squeue` muestra `PD` si el trabajo está en cola y `R` si está en ejecución.

**5. Bajar los resultados** (desde tu equipo):

```bash
scp -r usuario@servidor:facial_expression_project/results .
scp -r usuario@servidor:facial_expression_project/logs .
```

---

## Datos

Las **imágenes no se incluyen** en el repositorio; sí las etiquetas, las divisiones, los manifests y
los resúmenes, para que el proceso sea reproducible.

**Detección** (`data/detection/`): 492 fotos anotadas en Label Studio con una sola clase, `face`.

| Partición | Imágenes | Rostros |
|---|---|---|
| train | 394 | 458 |
| val | 49 | 55 |
| test | 49 | 54 |

- Se eliminaron los duplicados exactos. Las fotos con parientes (copias o fotos de la misma sesión)
  van todas a train, así que **val y test no comparten fotos con train**.
- Todas las imágenes se pasan a **escala de gris en 3 canales**, igual que en la app.
- `data.yaml` no tiene línea `path`, así que funciona en cualquier carpeta.

**Expresiones** (`data/classification/`, `data/landmarks/`):

- **Conjunto público** [«8 Facial Expressions for YOLO»](https://www.kaggle.com/datasets/aklimarimi/8-facial-expressions-for-yolo)
  (Kaggle, exportado de Roboflow, 67 302 imágenes). Se usa para entrenar la CNN. Su división original
  tenía la misma foto en varias particiones, así que se juntó y se volvió a dividir. Se excluyeron
  `contempt` y `sleepy`.
- **1 362 imágenes revisadas y reetiquetadas a mano** (incluye JAFFE). Entrenan la MLP y la fusión y
  forman val y test, porque se puede entrenar con etiquetas ruidosas pero hay que evaluar con
  etiquetas confiables.

| | enojo | disgusto | miedo | alegría | neutral | tristeza | sorpresa | total |
|---|---|---|---|---|---|---|---|---|
| train (CNN) | 11 311 | 4 399 | 5 232 | 14 280 | 5 760 | 12 055 | 8 834 | 61 871 |
| train revisadas (MLP) | 130 | 92 | 118 | 125 | 142 | 149 | 137 | 893 |
| val | 36 | 24 | 31 | 37 | 40 | 33 | 36 | 237 |
| test | 37 | 20 | 30 | 38 | 40 | 31 | 36 | 232 |

**Recorte del rostro:** cuadrado, centrado en la caja, con un margen del 15 % por lado y borde
replicado cuando se sale de la imagen, a 224×224 px. Con este recorte MediaPipe encuentra la cara en
el 98,8 % de las imágenes revisadas (frente al 93,2 % sin margen).

---

## Resultados

Medidos en los conjuntos de prueba, que no se usaron en ningún momento del entrenamiento.

**Detección** (49 imágenes, 54 rostros):

| Modelo | Precisión | Recall | mAP50 | mAP50-95 | Tiempo por imagen (CPU) |
|---|---|---|---|---|---|
| YOLO11n | 0,967 | 0,944 | 0,956 | 0,726 | ≈20 ms |
| YOLO26n | 0,979 | 0,944 | 0,954 | 0,721 | ≈20 ms |

**Expresiones** (232 imágenes revisadas a mano):

| Clasificador | F1 macro (IC 95 %) | Exactitud |
|---|---|---|
| Solo CNN | 0,756 (0,700-0,808) | 0,767 |
| Solo MLP | 0,631 (0,561-0,692) | 0,639 |
| Fusión CNN + MLP | 0,760 (0,701-0,811) | 0,772 |
| **Promedio CNN + MLP** | **0,763 (0,708-0,813)** | **0,772** |

- La CNN es claramente mejor que la MLP sola. Las combinaciones con la malla no mejoran el total de
  forma significativa, pero sí ayudan en algunas expresiones: con la fusión, el F1 de sorpresa sube
  de 0,74 a 0,85.
- Las confusiones más frecuentes son sorpresa → miedo, enojo → neutral y neutral → alegría.

Las curvas, las matrices de confusión y las métricas por clase están en `results/`.

---

## Limitaciones

- Los conjuntos de prueba son pequeños (54 rostros y 232 imágenes), así que diferencias de uno o dos
  puntos no son concluyentes.
- La CNN muestra algo de sobreajuste (0,91 de exactitud en train frente a 0,70 en val).
- Con umbrales muy bajos (≈0,05), el detector puede dar dos cajas parcialmente solapadas para un mismo
  rostro. Con el umbral por defecto (0,5) no ocurre.
- Rostros muy pequeños, de perfil o tapados reducen la detección y la precisión de la expresión.

---

## Créditos y referencias

Proyecto del curso de **Procesamiento de Imágenes**, Escuela Profesional de Ingeniería en Ciencia de
Datos e Inteligencia Artificial, Universidad Nacional Toribio Rodríguez de Mendoza de Amazonas (UNTRM).
Entrenado en el HPC de la UNTRM.

- Aklimarimi. *8 Facial Expressions for YOLO* [conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/aklimarimi/8-facial-expressions-for-yolo
- Ultralytics YOLO11 y YOLO26: https://docs.ultralytics.com
- MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- FastAPI: https://fastapi.tiangolo.com
- Label Studio: https://labelstud.io
