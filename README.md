# Proyecto Final — Machine Learning

Implementación, entrenamiento y evaluación de tres arquitecturas fundamentales de redes neuronales profundas (**MLP**, **CNN** y **RNN/LSTM**) en **TensorFlow/Keras** sobre tres conjuntos de datos reales y no triviales (datos tabulares, visión computacional y series temporales). Cada notebook sigue un flujo reproducible con exploración de datos (EDA), preprocesamiento sin fuga de información, entrenamiento con parada temprana y checkpoints, comparación contra una línea base en validación y prueba, visualizaciones y análisis de errores.

**Estudiante:** `Lilian Aguilar 16005941`  
---

## Tabla de contenidos

- [Estructura del repositorio](#estructura-del-repositorio)
- [Resumen de modelos y resultados](#resumen-de-modelos-y-resultados)
- [Datasets utilizados](#datasets-utilizados)
- [Modelos implementados y resultados detallados](#modelos-implementados-y-resultados-detallados)
- [Instalación y ejecución](#instalación-y-ejecución)
- [Conclusiones y aprendizajes](#conclusiones-y-aprendizajes)

---

## Estructura del repositorio

- [`01_MLP.ipynb`](./01_MLP.ipynb) — MLP para clasificación de variedades de frijol (*Dry Bean*).
- [`02_CNN.ipynb`](./02_CNN.ipynb) — CNN para clasificación de sprites pixel art RGBA 16×16.
- [`03_RNN.ipynb`](./03_RNN.ipynb) — LSTM residual para pronóstico de consumo energético.
- [`requirements.txt`](./requirements.txt) — Dependencias fijadas del proyecto.
- `artifacts/` — Checkpoints (`best.keras`) e historiales de entrenamiento de las corridas de referencia:
  - [`artifacts/mlp/20261209T033256982425Z/`](./artifacts/mlp/20261209T033256982425Z/) — Checkpoint (época 25) e historial ([`history.csv`](./artifacts/mlp/20261209T033256982425Z/history.csv)) de la MLP.
  - [`artifacts/cnn/20261209T033337903398Z/`](./artifacts/cnn/20261209T033337903398Z/) — Checkpoint (época 35) e historial ([`history.csv`](./artifacts/cnn/20261209T033337903398Z/history.csv)) de la CNN.
  - [`artifacts/rnn/20261210T041028654959Z/`](./artifacts/rnn/20261210T041028654959Z/) — Checkpoint (época 7) e historial ([`history.csv`](./artifacts/rnn/20261210T041028654959Z/history.csv)) de la LSTM.
- `README.md` — Documentación del proyecto.

---

## Resumen de modelos y resultados

| Notebook | Arquitectura | Problema y dataset | Línea base | Resultado en prueba (modelo) | Resultado en prueba (línea base) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`01_MLP.ipynb`](./01_MLP.ipynb) | **MLP** (`3,399` params) | Clasificación multiclase (7 variedades) · *Dry Bean* | Regresión logística | **92.47%** Exactitud · `0.2072` Loss · **93.73%** F1 macro | 92.18% Exactitud · 93.49% F1 macro |
| [`02_CNN.ipynb`](./02_CNN.ipynb) | **CNN** (`85,930` params) | Clasificación de sprites 16×16 RGBA (10 clases) · *Pixel Art Atlas 1.4M* | Clase mayoritaria (`apple`) | **98.95%** Exactitud · `0.0416` Loss · **98.95%** F1 macro | 9.79% Exactitud · 1.78% F1 macro |
| [`03_RNN.ipynb`](./03_RNN.ipynb) | **LSTM residual** (`7,073` params) | Pronóstico a 10 min (ventanas de 6 h) · *Appliances Energy Prediction* | Persistencia ($y_{t-1}$) | **25.76 Wh** MAE · **61.56 Wh** RMSE | 26.74 Wh MAE · 66.84 Wh RMSE |

---

## Datasets utilizados

Todos los conjuntos de datos seleccionados evitan datasets introductorios básicos (como MNIST, Fashion-MNIST, CIFAR-10 o Iris) y presentan retos reales de desbalanceo, ambigüedad visual o dinámica temporal.

### 1. Dry Bean Dataset (UCI ML Repository · ID 602) — `01_MLP.ipynb`
- **Fuente:** [Dry Bean (UCI)](https://archive.ics.uci.edu/dataset/602/dry%2Bbean%2Bdataset), cargado mediante `ucimlrepo`.
- **Descripción:** **13,611** registros con **16 características morfológicas** continuas (`Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRatio`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `Roundness`, `Compactness`, `ShapeFactor1`–`ShapeFactor4`) para clasificar granos de frijol seco en **7 variedades**: `BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER` y `SIRA`.
- **Limpieza y partición:** Sin valores faltantes. Se eliminaron **68 filas duplicadas exactas** (0 conflictos de etiqueta con medidas idénticas), conservando **13,543** muestras únicas. Se aplicó una partición estratificada **70/15/15** (`SEED = 42`): **9,480** entrenamiento, **2,031** validación y **2,032** prueba, con `StandardScaler` y `LabelEncoder` ajustados exclusivamente en entrenamiento.

### 2. Pixel Art Atlas 1.4M (Hugging Face) — `02_CNN.ipynb`
- **Fuente:** [`Angais/pixel-art-atlas-1.4m`](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m) (revisión fijada `bf78f8c8cbafa6d07718111a94d41e2dd79ddaa7`), leído por *streaming* desde la partición `train` y almacenado en caché local (`~/.cache/proyectoml/pixel-art-atlas-phase2.npz`).
- **Descripción:** Subconjunto balanceado de **2,000 sprites** RGBA de **16 × 16 píxeles** (4 canales, 200 ejemplos válidos por categoría) en **10 clases** definidas por el campo `subject`: `apple`, `lantern`, `lighthouse`, `lobster`, `pony`, `printer`, `rocket`, `sailboat`, `skirt` y `tiger`.
- **Limpieza y partición:** Se verificó la ausencia de copias exactas y etiquetas contradictorias (0 retiradas). Para evitar fuga de sprites casi idénticos entre particiones, se alineó la región visible y se agruparon sprites con distancia Manhattan $\le 16$ en escala `[0, 1]` (**1,999 grupos** de similitud; 1 grupo con más de un sprite). Se dividió mediante `StratifiedGroupKFold(n_splits=7)` (5 pliegues entrenamiento, 1 validación, 1 prueba): **1,428** entrenamiento, **286** validación y **286** prueba.

### 3. Appliances Energy Prediction (UCI ML Repository · ID 374) — `03_RNN.ipynb`
- **Fuente:** [Appliances Energy Prediction (UCI)](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction), cargado mediante `ucimlrepo`.
- **Descripción:** Serie temporal continua de **19,735** observaciones tomadas cada **10 minutos** entre el `2016-01-11 17:00:00` y el `2016-05-27 18:00:00` (~4.5 meses de una vivienda), sin valores faltantes ni huecos temporales tras normalizar el formato de fecha.
- **Variables y partición:** Ventanas deslizantes de **36 pasos** (6 horas de historial) con **22 variables** por paso: consumo objetivo previo (`Appliances`), iluminación (`lights`), temperatura y humedad de 8 zonas interiores (`T1`–`T5`, `T7`–`T9`, `RH_1`–`RH_5`, `RH_7`–`RH_9`), y codificación cíclica ($\sin/\cos$) de hora del día y día de la semana (excluyendo variables meteorológicas externas interpoladas desde registros horarios). Partición cronológica **70/15/15** con `StandardScaler` ajustado solo en el tramo inicial de entrenamiento (`13,814` registros): **13,778** ventanas de entrenamiento, **2,960** de validación y **2,961** de prueba, manteniendo el objetivo en **Wh**.

---

## Modelos implementados y resultados detallados

### 1. Multi-Layer Perceptron (`01_MLP.ipynb` · `dry_bean_mlp`)
- **Arquitectura:** `Input(16)` → `Dense(64, ReLU)` → `Dense(32, ReLU)` → `Dense(7, logits)` (**3,399 parámetros entrenables**).
- **Entrenamiento:** Optimizador `Adam(lr=1e-3)`, pérdida `SparseCategoricalCrossentropy(from_logits=True)`, `batch_size=128`, hasta 40 épocas con `EarlyStopping(monitor="val_loss", patience=8)`. El mejor checkpoint se obtuvo en la **época 25 de 33**.
- **Resultados:**
  - **Validación:** Exactitud de **92.76%** (`val_loss = 0.2036`) frente a **92.07%** de la regresión logística.
  - **Prueba (`2,032` granos):** Exactitud de **92.47%** (`loss = 0.2072`), precisión macro **93.71%**, recall macro **93.77%** y F1 macro **93.73%** (+0.30 pp sobre regresión logística, que obtuvo 92.18% de exactitud).
  - **Análisis de errores:** Se registraron **153 errores**. La clase `BOMBAY` logró `F1 = 1.000`, mientras que `SIRA` presentó el menor recall (**88.9%**). La confusión bidireccional entre `DERMASON` y `SIRA` (45 `DERMASON → SIRA` y 34 `SIRA → DERMASON`) concentró **79 de los 153 errores**.

### 2. Convolutional Neural Network (`02_CNN.ipynb` · `pixel_art_cnn`)
- **Arquitectura:** `Input(16, 16, 4)` → `RandomTranslation(±1/16, relleno transparente, vecino más cercano)` → `Conv2D(32, 3×3, ReLU, same)` → `MaxPooling2D(2×2)` → `Conv2D(64, 3×3, ReLU, same)` → `MaxPooling2D(2×2)` → `Flatten()` → `Dense(64, ReLU)` → `Dropout(0.25)` → `Dense(10, logits)` (**85,930 parámetros entrenables**).
- **Entrenamiento:** Optimizador `Adam(lr=1e-3)`, pérdida `SparseCategoricalCrossentropy(from_logits=True)`, `batch_size=64`, hasta 35 épocas con `EarlyStopping(monitor="val_loss", patience=8)`. El mejor checkpoint alcanzó la **época 35 de 35**.
- **Resultados:**
  - **Validación:** Exactitud de **99.30%** (`val_loss = 0.0338`) frente a **9.79%** de la línea base de clase mayoritaria (`apple`).
  - **Prueba (`286` sprites):** Exactitud de **98.95%** (`loss = 0.0416`), precisión macro **98.99%**, recall macro **98.94%** y F1 macro **98.95%** (+89.16 pp sobre la línea base).
  - **Análisis de errores:** Solo **3 errores de 286** (`pony → lighthouse`, `skirt → lantern` y `tiger → rocket`), asociados a siluetas estrechas/verticales; `pony` y `tiger` tuvieron el menor recall (**96.4%**).

### 3. Recurrent Neural Network / LSTM (`03_RNN.ipynb` · `appliances_energy_lstm`)
- **Arquitectura:** Modelo funcional residual respecto a la última observación: toma el último consumo de la ventana (`ultimo_consumo`, desescalado a Wh) y le suma la salida de `LSTM(32)` → `Dense(1, kernel_initializer="zeros")` desescalada a Wh (`correccion_wh`), aplicando `ReLU` final (`consumo_wh`) para garantizar pronósticos no negativos (**7,073 parámetros entrenables**). Al inicio del entrenamiento la corrección es nula y equivale a persistencia.
- **Entrenamiento:** Optimizador `Adam(lr=1e-3)`, pérdida `MeanAbsoluteError()` (Wh), `batch_size=128`, hasta 40 épocas con `EarlyStopping(monitor="val_loss", patience=8)`. El mejor checkpoint se guardó en la **época 7 de 15**.
- **Resultados:**
  - **Validación:** MAE de **24.24 Wh** (`val_loss = 24.2403`) y RMSE de **60.52 Wh**, frente a **26.16 Wh** de MAE y **66.43 Wh** de RMSE en persistencia.
  - **Prueba (`2,961` intervalos):** MAE de **25.76 Wh** y RMSE de **61.56 Wh**, frente a **26.74 Wh** de MAE y **66.84 Wh** de RMSE en persistencia (**-3.7%** de MAE).
  - **Análisis por régimen:** En consumo habitual ($\le 210\text{ Wh}$, percentil 90 de entrenamiento; `2,721` intervalos), el MAE baja a **15.27 Wh** (persistencia: `15.92 Wh`). En consumo alto ($> 210\text{ Wh}$; `240` intervalos con media `359.79 Wh`), el MAE asciende a **144.60 Wh** (persistencia: `149.42 Wh`) con un sesgo promedio de **-110.07 Wh**, concentrándose los mayores errores en aumentos bruscos e impredecibles de encendido.

---

## Instalación y ejecución

### Ejecución local

1. **Obtener el proyecto.** Clonar y descargar el repositorio.

2. **Crear el entorno con Python 3.12 de 64 bits, instalar las dependencias y abrir JupyterLab.** Los notebooks pueden ejecutarse con CPU. Para una plataforma sin un paquete compatible de TensorFlow, usar Google Colab.

   En **Windows (PowerShell)**:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m jupyterlab
   ```

   En **Linux / macOS**:
   ```bash
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   .venv/bin/python -m jupyterlab
   ```

3. **Ejecutar el notebook a revisar.** Seleccionar el kernel de Python 3.12 del entorno `.venv` y ejecutar las celdas de arriba abajo. Cada notebook se puede ejecutar de forma independiente.
   > **Nota:** La primera ejecución requiere conexión a internet para descargar los datasets desde UCI (`ucimlrepo`) y Hugging Face (`datasets`). El notebook `02_CNN.ipynb` guarda automáticamente el subconjunto descargado en `~/.cache/proyectoml/pixel-art-atlas-phase2.npz`.

### Ejecución en Google Colab
Cada notebook detecta automáticamente el entorno Colab (`IN_COLAB`) en su primera celda e instala las librerías faltantes con `pip`.
- Si se abre únicamente el archivo `.ipynb`, se entrenará un modelo nuevo desde cero.
- Si se sube el repositorio completo (incluyendo `artifacts/`), se debe ajustar `PROJECT_DIR` en la primera celda para reutilizar los checkpoints de referencia.

### Control de reproducibilidad y reentrenamiento (`RETRAIN`)
Cada notebook fija `SEED = 42` y expone la bandera `RETRAIN` en la sección de entrenamiento:
- `RETRAIN = None` *(por defecto)*: carga el checkpoint de referencia (`best.keras`) y su `history.csv` desde `artifacts/` si están disponibles, verificando que la pérdida de validación coincida con el historial; de lo contrario, entrena un modelo nuevo.
- `RETRAIN = True`: entrena desde cero y guarda una nueva carpeta con marca de tiempo UTC en `artifacts/`.
- `RETRAIN = False`: exige los archivos de referencia y lanza un error si no se encuentran.

---

## Conclusiones y aprendizajes

1. **La arquitectura debe responder a la estructura del dato y compararse contra una línea base:** En datos tabulares morfológicos (`Dry Bean`), las clases ya son casi linealmente separables tras estandarizar las 16 variables, por lo que la MLP superó a la regresión logística por apenas **+0.30 pp** (92.47% vs. 92.18%). En contraste, en imágenes de baja resolución (`16 × 16 × 4`), aprovechar la localidad espacial y el canal alfa mediante convoluciones y `RandomTranslation` permitió alcanzar **98.95%** (+89.16 pp sobre la clase mayoritaria).
2. **Formulación residual para series temporales de alta inercia:** En intervalos de 10 minutos, el consumo eléctrico presenta fuerte autocorrelación (la línea base de persistencia ya logra `26.74 Wh` de MAE). Formular la LSTM para predecir únicamente la *corrección* sobre el último valor observado estabilizó el aprendizaje y redujo el MAE en **3.7%** (`25.76 Wh`), aunque los picos repentinos por encendido de electrodomésticos siguen siendo difíciles de anticipar solo con sensores ambientales internos (`-110.07 Wh` de sesgo en consumo alto).
3. **Prevención rigurosa de fuga de información (*data leakage*):** Eliminar duplicados antes de particionar en `01_MLP.ipynb`, agrupar sprites visualmente similares con `StratifiedGroupKFold` en `02_CNN.ipynb`, y respetar el orden cronológico ajustando `StandardScaler` únicamente sobre el bloque de entrenamiento en `03_RNN.ipynb` garantizan métricas honestas en prueba.
4. **Reproducibilidad y análisis de errores:** Combinar semillas fijas, `ModelCheckpoint`, registro en CSV y matrices de confusión o análisis por régimen permite diagnosticar dónde falla cada modelo (confusión entre variedades morfológicamente cercanas como `DERMASON`/`SIRA`, siluetas verticales estrechas en sprites o picos de demanda eléctrica) y orientar futuras mejoras como calibración de probabilidades o variables de contexto adicionales.
