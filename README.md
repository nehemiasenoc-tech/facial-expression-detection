# Facial Expression Project

Sistema de detección de rostros (YOLO11n, comparado con YOLO26n) y clasificación de expresiones
faciales con un modelo híbrido: una CNN sobre el recorte del rostro y una MLP sobre los puntos
faciales de MediaPipe, combinadas por promedio ponderado de probabilidades (modo por defecto) o por
una capa de fusión entrenada. Incluye una app web (FastAPI) que analiza imágenes y la cámara web en
tiempo real.

Proyecto del curso de Procesamiento de Imágenes (UNTRM). Entrenamiento en el HPC de la universidad
con SLURM.

**7 clases:** angry, disgust, fear, happy, neutral, sad, surprise (en la app: enojo, disgusto, miedo,
alegría, neutral, tristeza y sorpresa).

## Estado (7 de diciembre de 2026)

| Etapa | Estado |
|---|---|
| Datos de detección (394/49/49, gris, sin fuga) | ✅ |
| Detector YOLO11n entrenado en el HPC (CPU, ≈ 1,8 h) | ✅ test corregido (54 rostros): P 0,967 · R 0,944 · mAP50 0,956 · mAP50-95 0,726 |
| YOLO26n para comparar (GPU L4, ≈ 9 min) | ✅ test: P 0,979 · R 0,944 · mAP50 0,954 · mAP50-95 0,721 (empate práctico) |
| Datos de clasificación (división, recortes, puntos) | ✅ |
| Clasificador CNN / MLP / fusión entrenado en el HPC (GPU, ≈ 11 min) | ✅ F1 macro de test: CNN 0,756 · MLP 0,631 · fusión 0,760 · promedio 0,763 |
| App (FastAPI + página web, en la laptop) | ✅ imagen y cámara web; detector, clasificador y modo a elección (por defecto: promedio) |

## Estructura

```
app/            API FastAPI (corre en la laptop)
  services/     preprocessing.py, face_mesh.py y classification.py: COMPARTIDOS con scripts/
frontend/       página web
scripts/        preparación de datos, entrenamiento y evaluación
hpc/            trabajos SLURM
data/
  raw/labelstudio_detection/   exportación original de Label Studio (intacta)
  detection/                   dataset YOLO + división congelada
  classification/              recortes 224 px por partición y clase + división congelada
  landmarks/                   puntos y blendshapes de MediaPipe
models/         pesos finales que usa la app (una subcarpeta por modelo)
results/        métricas, gráficas y auditorías
logs/           salidas de SLURM
```

**Regla del proyecto:** el recorte del rostro, la conversión a gris del detector y la normalización
de los puntos están escritos **una sola vez** en `app/services/`. Los scripts de entrenamiento y la
app importan las mismas funciones, así que no pueden recortar ni convertir de forma distinta.

## Scripts, en el orden en que se usan

| Script | Dónde | Qué hace |
|---|---|---|
| `audit_detection.py` | laptop | Duplicados y parientes del conjunto de detección; propone la división por grupos |
| `prepare_detection.py` | laptop | Genera `data/detection/` (gris `gray3`) desde la exportación y la división congelada |
| `train_yolo.py` | HPC | Entrena YOLO11n (o YOLO26n con `--arch yolo26n`) desde cero y lo evalúa en test |
| `audit_classification.py` | laptop | Duplicados, etiquetas del autor y división de clasificación |
| `prepare_classification.py` | laptop | Recortes de 224 px en `data/classification/` |
| `check_mediapipe_margin.py` | laptop | Experimento que eligió el margen del recorte |
| `extract_landmarks.py` | laptop | Puntos y blendshapes de MediaPipe → `data/landmarks/` |
| `train_classifier.py` | HPC | CNN, MLP y fusión, por etapas |
| `evaluate_models.py` | HPC | Comparación CNN / MLP / fusión / promedio en val y test |
| `paired_bootstrap.py` | laptop | Bootstrap pareado de las diferencias de F1 entre variantes |

Ejecutar siempre desde la raíz del proyecto (`python scripts/<script>.py --help`).

## Datos de detección (`data/detection/`)

| Partición | Imágenes | Cajas |
|---|---|---|
| `train` | 394 | 458 |
| `val` | 49 | 55 |
| `test` | 49 | 54 |
| **Total** | **492** | **567** |

- La exportación original tiene 500 imágenes de Roboflow con copias aumentadas. Hay ≈411 fotos distintas.
- **Se eliminaron solo los 8 duplicados exactos.** Todas las imágenes con parientes (copias de la
  misma foto o fotos de la misma sesión) están en train; **val y test solo tienen imágenes sin
  parientes**. Estratificado por uno o varios rostros, semilla 42.
- **Todas las imágenes están en gris replicado en 3 canales (`gray3`)**, porque el 70 % del material
  ya era gris. El detector recibe gris también en la app (`models/yolo11n_face/preprocessing.json`).
- **El 5/12/2026 se eliminó una caja accidental** en `test/3c9a2948-30_jpeg.rf.874714d…`. La
  exportación tenía 578 cajas.
- **La división está congelada** en `detection_split.csv`: es con la que se entrenó y evaluó el
  detector. `audit_detection.py` no la sobrescribe por defecto. Volver a correrlo da otra división,
  porque la corrección de la caja cambió el conteo usado para estratificar. Su reporte original está
  en `results/detection/data_audit/`.
- `data.yaml` **no tiene línea `path`** a propósito: Ultralytics toma como raíz la carpeta del YAML y
  así funciona igual en la laptop y en el HPC.

## Datos de clasificación (`data/classification/`, `data/landmarks/`)

**Fuentes.** Están fuera del repositorio por su tamaño y se pasan con `--archive` y `--reviewed`:

- **Dataset A: «8 Facial Expressions for YOLO»** ([Kaggle](https://www.kaggle.com/datasets/aklimarimi/8-facial-expressions-for-yolo),
  exportado de Roboflow; 67 302 imágenes, una caja con la
  expresión por imagen, 4,4 GB). Es la fuente de la CNN. Su división original tenía fuga (1 319 fotos
  base en varias particiones), así que se juntaron train/valid/test y se redividió. Se excluyeron
  `contempt` y `sleepy`.
- **Dataset B: imágenes revisadas a mano por el autor** (`Masck_separated`, incluye JAFFE). Son 1 362:
  angry 203, disgust 136, fear 179, happy 200, neutral 222, sad 213, surprise 209. Casi todas son
  copias de A. En ≈25 % el autor corrigió la etiqueta de A (p. ej., contempt→neutral 52,
  fear→surprise 23); **sus etiquetas mandan**.
- FER-2013 y FER+ se descartaron: son las mismas fotos, de 48 px, y la copia de FER+ estaba
  equilibrada artificialmente con copias que cruzaban las particiones.

**División (`classification_split.csv`, congelada, semilla 42).** Agrupa por foto (copias idénticas o
del mismo original de Roboflow) y por grupo (foto + parientes casi idénticos; JAFFE por persona).
**Val y test solo contienen imágenes revisadas por el autor y sin parientes**, porque se puede entrenar
con etiquetas ruidosas pero hay que evaluar con etiquetas confiables. Es una sola división para CNN,
MLP y fusión. Verificado: 0 grupos repartidos entre particiones y 0 imágenes no revisadas en val/test.

| | angry | disgust | fear | happy | neutral | sad | surprise | total |
|---|---|---|---|---|---|---|---|---|
| train (CNN) | 11 311 | 4 399 | 5 232 | 14 280 | 5 760 | 12 055 | 8 834 | 61 871 |
| train revisadas (MLP) | 130 | 92 | 118 | 125 | 142 | 149 | 137 | 893 |
| val | 36 | 24 | 31 | 37 | 40 | 33 | 36 | 237 |
| test | 37 | 20 | 30 | 38 | 40 | 31 | 36 | 232 |

**Recortes (`prepare_classification.py`).** Cuadrado centrado en la caja, margen 0,15 por lado, borde
replicado si se sale de la imagen, 224×224 px, desde la imagen original a color. Las imágenes sin
caja (JAFFE) se usan completas. Total: 62 340 recortes. El margen se eligió con
`check_mediapipe_margin.py`:

| Recorte | MediaPipe encuentra la cara |
|---|---|
| imagen completa | 96,3 % |
| sin margen | 93,2 % |
| margen 15 % cortando en el borde | 97,7 % |
| **margen 15 % + borde replicado** | **98,4 %** (100 % en fotos que eran casi solo rostro) |

**Puntos (`extract_landmarks.py`).** MediaPipe 1.3.0 (API Tasks) con
`models/face_landmarker/face_landmarker.task`. Encuentra la cara en 1 346 de las 1 362 revisadas (98,8 %).
Por imagen guarda 478 puntos crudos, 478 normalizados (centro en la nariz, escala por la distancia
entre ojos, ojos horizontales) y 52 blendshapes. Si MediaPipe no encuentra la cara, la MLP omite la
imagen y la fusión usa solo la CNN, tanto en la evaluación como en la app.

**Regenerar en la laptop**, con las rutas de las fuentes:

```bash
A="<ruta>/8 Facial Expressions you need"
R="<ruta>/Masck_separated"
python scripts/audit_classification.py --archive "$A" --reviewed "$R"
python scripts/prepare_classification.py --archive "$A" --reviewed "$R"
python scripts/extract_landmarks.py
```

Se verificó que este procedimiento reproduce byte a byte la división, los recortes y los puntos.

## Entornos

| Dónde | Instalación |
|---|---|
| **Laptop** (preparación, MediaPipe, app) | `pip install -r requirements-app.txt` |
| **HPC** (entrenamiento) | módulo `Python/3.12.7`; primero `pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128` (el driver del clúster es CUDA 12.8), luego `pip install -r requirements.txt`. Usar `TMPDIR` en el home, porque el disco raíz del nodo de acceso está casi lleno |

**Qué subir al HPC.** Solo lo necesario para entrenar (≈1,3 GB): `scripts/`, `hpc/`, `app/services/`
(funciones compartidas), `requirements.txt`, `data/detection/`, `data/classification/` y
`data/landmarks/`. `frontend/`, el resto de `app/`, `models/` y `data/raw/` no hacen falta allí.

**Qué va a GitHub.** Código, documentación, etiquetas, manifests, divisiones y configuraciones, pesos
finales de `models/`, métricas y gráficas de `results/`, y logs de SLURM. Las imágenes, `landmarks.npz`
(se regenera), `last.pt` y los entornos virtuales quedan fuera (`.gitignore`).

## Entrenamiento del detector en el HPC

`scripts/train_yolo.py` entrena `yolo11n.yaml` **desde cero** (sin pesos preentrenados) y evalúa el
mejor modelo en test. Resultados en `results/detection/training/` y `results/detection/evaluation/`.

```bash
cd ~/facial_expression_project
EPOCHS=300 PATIENCE=50 sbatch hpc/train_yolo.sh
squeue -u $USER
tail -f logs/yolo_face_<jobid>.out
```

`hpc/train_yolo.sh` pide la partición `gpu`. YOLO11n se entrenó en la partición de CPU, porque las
GPU estaban ocupadas: `sbatch -p intel --gres=none -c 32 -t 12:00:00 hpc/train_yolo.sh`. Fueron
≈25 s por época y el entrenamiento se detuvo en la época 255 (mejor ≈205), tras ≈1,8 h. En CPU,
Ultralytics usa `workers=0` y no usa AMP.

**Resultado en test** (49 imágenes, 54 rostros; `results/detection/evaluation/test_corrected/`):
precisión 0,967; recall 0,944; mAP@0.5 0,956; mAP@0.5:0.95 0,726. Para reevaluar:
`sbatch hpc/evaluate_yolo.sh`. El peso de la app está en `models/yolo11n_face/best.pt`.

### Comparación con YOLO26n

`train_yolo.py --arch yolo26n` entrena YOLO26n (la arquitectura más reciente de Ultralytics, sin DFL
y sin NMS) en **las mismas condiciones** que YOLO11n: mismos datos y división, 300 épocas, paciencia
50, semilla 42, 640 px y desde cero. La única diferencia es que se entrenó en una GPU L4
(≈2,1 s por época, ≈9 min; en CPU iba a ≈29 s por época, unas 13 veces más lento).

```bash
ARCH=yolo26n sbatch -J yolo26_face hpc/train_yolo.sh
```

| Test (54 rostros) | Precisión | Recall | mAP50 | mAP50-95 | ms/imagen (laptop, CPU) |
|---|---|---|---|---|---|
| YOLO11n | 0,967 | 0,944 | 0,956 | 0,726 | ≈20 |
| YOLO26n | 0,979 | 0,944 | 0,954 | 0,721 | ≈20 |

Las diferencias son de un punto o menos y no son concluyentes con 54 rostros: YOLO11n sigue como
detector principal.

Resultados: `results/detection/training/yolo26n_face/` y `results/detection/evaluation/yolo26n_test/metrics.json`.
Para usarlo en la app, en la laptop:

```bash
mkdir -p models/yolo26n_face
cp results/detection/training/yolo26n_face/weights/best.pt models/yolo26n_face/
cp models/yolo11n_face/preprocessing.json models/yolo26n_face/
```

La app detecta sola todo detector que haya en `models/` y lo ofrece en la lista «Detector».

## Clasificador de expresiones

Definido en `app/services/classification.py`. La app usa este mismo archivo.

| Parte | Entrada | Arquitectura | Datos de entrenamiento |
|---|---|---|---|
| **CNN** | recorte en gris, 96×96 | tipo VGG con BatchNorm (≈1,2 M parámetros), desde cero | todo el train (61 871) |
| **MLP** | blendshapes, puntos normalizados o ambos (se elige en val) | 2 capas ocultas (256 → 128) | 883 revisadas con puntos |
| **Fusión** | vectores internos de CNN (256) y MLP (128), ambas congeladas | LayerNorm + 1 capa oculta | 883 revisadas con puntos |

**CNN**
- **Muestreo balanceado:** cada clase pesa lo mismo y, dentro de una clase, cada foto pesa lo mismo, así las copias de Roboflow no cuentan de más.
- **Aumento de datos:** espejo, rotación ±10°, escala y desplazamiento, brillo y contraste.
- **Ruido de etiquetas:** *label smoothing* 0,1.
- **Selección:** se guarda el mejor modelo según el F1 macro en val.

**MLP:** se prueban 3 tipos de características × 3 semillas; queda la combinación con mejor F1 medio en val (ganó «ambos»: puntos + blendshapes).

**Fusión**
- Se entrena solo la capa de fusión.
- Como referencia se calcula también un promedio ponderado de probabilidades, con el peso elegido en val.
- Si MediaPipe no encuentra la cara, se usa solo la CNN.

`evaluate_models.py` compara **cnn**, **mlp**, **mlp+respaldo**, **fusion** y **promedio** sobre las mismas imágenes. Calcula exactitud y F1 macro en val y test; en test añade un IC 95 % por bootstrap, métricas por clase y matrices de confusión.

Salidas:
- `results/classification/training/{cnn,mlp,fusion}/`: `best.pt`, `history.csv`, `curves.png`, `metrics.json`.
- `results/classification/evaluation/`.

```bash
sbatch hpc/train_classifier.sh
sbatch -p intel --gres=none -c 32 -t 12:00:00 hpc/train_classifier.sh
STAGE=eval sbatch hpc/train_classifier.sh
```

- La primera línea usa la GPU.
- La segunda es para cuando las GPU están ocupadas: entrena en CPU.
- `STAGE` admite `all`, `cnn`, `mlp`, `fusion` o `eval` (`eval` solo vuelve a evaluar).

### Resultados del clasificador

Entrenado en una GPU L4 (≈11 min en total; la CNN, 40 épocas de ≈14 s). Test: 232 imágenes revisadas
a mano (la MLP sola, en las 230 con puntos).

| Variante | F1 macro (IC 95 %) | Exactitud |
|---|---|---|
| Solo CNN | 0,756 (0,700-0,808) | 0,767 |
| Solo MLP | 0,631 (0,561-0,692) | 0,639 |
| MLP + respaldo CNN | 0,629 (0,566-0,688) | 0,638 |
| Fusión | 0,760 (0,701-0,811) | 0,772 |
| **Promedio** (app) | **0,763 (0,708-0,813)** | **0,772** |

Bootstrap pareado (`scripts/paired_bootstrap.py`, 5 000 repeticiones;
`results/classification/evaluation/paired_bootstrap.csv`): la CNN supera claramente a la MLP
(+0,126, IC +0,052 a +0,200), pero fusión y promedio no superan a la CNN de forma significativa
(+0,005 y +0,007). Por clase, la malla sí ayuda en sorpresa (F1 0,74 → 0,85 con la fusión), miedo y
neutral, y empeora tristeza.

## Subir el proyecto al HPC

Se sube solo lo necesario para entrenar y evaluar, ≈1,3 GB:
- código: `app`, `scripts`, `hpc`;
- `requirements.txt`;
- `models/yolo11n_face`;
- datos: `data/detection`, `data/classification`, `data/landmarks`;
- la carpeta `logs/`, que SLURM necesita para escribir.

**1.** En la laptop, desde la raíz del proyecto (`usuario@ip-del-hpc` es tu usuario y la dirección del HPC):

```bash
ssh usuario@ip-del-hpc "mkdir -p facial_expression_project/data facial_expression_project/models facial_expression_project/logs"
scp -r app scripts hpc requirements.txt usuario@ip-del-hpc:facial_expression_project/
scp -r models/yolo11n_face usuario@ip-del-hpc:facial_expression_project/models/
scp -r data/detection data/classification data/landmarks usuario@ip-del-hpc:facial_expression_project/data/
```

**2.** En el HPC (nodo de acceso), crear el entorno:

```bash
cd ~/facial_expression_project
module load Python/3.12.7
python -m venv .venv
source .venv/bin/activate
mkdir -p ~/tmp
export TMPDIR=~/tmp
pip install --upgrade pip
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

`module load Python/3.12.7` debe ir antes de crear el venv; si no, queda con el Python del sistema.

**3.** Enviar los trabajos (por defecto a la GPU; con `-p intel --gres=none -c 32` van a la CPU):

```bash
sbatch hpc/train_classifier.sh
ARCH=yolo26n sbatch -J yolo26_face hpc/train_yolo.sh
sbatch -p intel --gres=none -c 32 -t 12:00:00 hpc/train_yolo.sh
sbatch hpc/evaluate_yolo.sh
```

**4.** Ver si están en cola (`PD`) o corriendo (`R`), seguir el registro o cancelar:

```bash
squeue -u $USER
sinfo
tail -f logs/expr_clf_<id>.out
scancel <id>
```

**5.** En la laptop, bajar resultados y registros:

```bash
scp -r usuario@ip-del-hpc:facial_expression_project/results .
scp -r usuario@ip-del-hpc:facial_expression_project/logs .
```

## App (laptop)

La app es una API FastAPI con una página web. Corre en la laptop, no en el HPC.

```bash
pip install -r requirements-app.txt          # una vez, en el .venv de la laptop
uvicorn app.main:app --reload                # desde la raíz del proyecto
```

- Interfaz: http://127.0.0.1:8000
- Documentación de la API: http://127.0.0.1:8000/docs

En la página se sube una imagen (también se puede arrastrar o pegar con Ctrl+V) o se usa la **cámara web**, y se elige:

- **Tarea**: *Completo* (detección + expresión), *Solo detección* (prueba el detector) o
  *Solo clasificación* (sin detector: la imagen entera es un rostro; prueba el clasificador con recortes de cara).
- **Detector**: YOLO11n o YOLO26n (si está en `models/`), con su mAP50 de test.
- **Clasificador**: fusión, promedio, solo CNN o solo MLP, con su F1 de test.
- **Umbral** del detector: barra entre 0,05 y 0,95; empieza en 0,5.
- **Comparar todos los modelos**: muestra en cada rostro lo que decide cada modelo.

**Cámara web** (botón *Usar cámara web*): el navegador pide permiso (funciona en `127.0.0.1` o `localhost`). La página
toma un fotograma del video (espejado, de 640 px de lado mayor), lo envía a `/api/predict` y, al recibir la respuesta,
envía el siguiente: nunca hay más de una petición en curso, así que si la laptop va lenta se saltan fotogramas en lugar
de acumular retraso (en la laptop, con un rostro: ≈ 20 fotogramas analizados/s y ≈ 40 ms de latencia). Las cajas se dibujan sobre el video en vivo y abajo se muestran los fotogramas analizados por
segundo y la latencia. Con *Suavizado temporal* cada rostro se sigue entre fotogramas por solapamiento de cajas y sus
probabilidades se promedian con las anteriores (media móvil exponencial con constante de tiempo de 0,4 s, así que se comporta igual a cualquier velocidad), para que la
expresión no salte de un fotograma a otro. *Capturar* descarga el fotograma anotado y *Detener cámara* deja el último
fotograma como una imagen subida. Los fotogramas se procesan en memoria y no se guardan.

El resultado se puede descargar como PNG con las cajas. Las métricas completas, las gráficas y las
comparaciones van en el informe y la presentación, no en la app.

**Qué hace por cada imagen** (`app/services/inference.py`):
1. YOLO detecta los rostros en gris. Se quitan las cajas anidadas, es decir, una caja pequeña dentro de otra de mayor confianza (`suppress_nested`).
2. Cada rostro se recorta del original a color con el mismo criterio del entrenamiento (`crop_face_xyxy`).
3. MediaPipe busca los puntos. Si no los encuentra, los modos que usan la MLP pasan a la CNN (respaldo), y la página lo indica.
4. La respuesta trae, por rostro:
   - la caja y la confianza de detección;
   - la expresión y las probabilidades de las 7 clases;
   - el modelo usado y la decisión de cada modelo (`by_model`).

| Ruta | Uso |
|---|---|
| `POST /api/predict` | Formulario: `image` (JPG, PNG, WEBP o BMP; máx. 15 MB), `confidence`, `task` (`completo`, `deteccion` o `clasificacion`), `detector` y `mode` (`fusion`, `promedio`, `cnn` o `mlp`) |
| `GET /api/models` | Modelos cargados, detectores y modos disponibles, y métricas de test |

Si falta algún modelo, la app arranca igual con lo que haya (por ejemplo, solo detección) y lo informa en la página.

**Modo por defecto del clasificador**: `CLASSIFIER_MODE` (`promedio` por defecto, elegido con los resultados de
`evaluate_models.py`: F1 macro de test 0,763, equivalente a la CNN y a la fusión según un bootstrap pareado). En la página
se puede cambiar en cada análisis a fusión, CNN o MLP; para arrancar con otro modo: `CLASSIFIER_MODE=cnn uvicorn app.main:app`.

**Usar una carpeta de entrenamiento sin copiarla a `models/`**: `CLASSIFIER_DIR=results/classification/training uvicorn app.main:app`.

**Copiar los modelos entrenados a `models/`** (ya están copiados en este repositorio):

```bash
mkdir -p models/cnn_expression models/mlp_landmarks models/fusion
cp results/classification/training/cnn/best.pt models/cnn_expression/
cp results/classification/training/mlp/best.pt models/mlp_landmarks/
cp results/classification/training/fusion/best.pt models/fusion/
```

Latencia medida en la laptop (CPU, 2 rostros): ≈60-70 ms por imagen. La primera petición tarda ~1-3 s mientras se cargan los modelos.

**Limitación conocida:** con umbrales muy bajos (≈0,05) el detector puede dar dos cajas parcialmente
solapadas para un mismo rostro; `suppress_nested` solo quita cajas contenidas en otra. Con el umbral
por defecto (0,5) no ocurre.
