# Semi-Supervised Learning — Magic: The Gathering Art Classification

Clasificación del arte de cartas MTG por color usando aprendizaje semi supervisado.
Proyecto práctico para el curso de **Data Mining, Semestre 01-2026**.

---

## El Problema

Magic: The Gathering tiene más de 30,000 cartas únicas. Cada carta pertenece a uno de 5 colores que define su mecánica de juego. El arte se encarga a cientos de artistas independientes y se produce **antes** de que la mecánica del juego esté completamente definida.

**Escenario SSL natural:**
- 🎨 Miles de ilustraciones sin color asignado todavía → `D_U` (sin etiquetar)
- ✅ Cartas publicadas con color conocido → `D_L` (etiquetadas)

| Color | Temática visual |
|---|---|
| ⚪ White | Luz, ángeles, caballeros, arquitectura |
| 🔵 Blue | Agua, cielo, ilusiones, magos |
| ⚫ Black | Oscuridad, no-muertos, demonios |
| 🔴 Red | Fuego, dragones, goblins, montañas |
| 🟢 Green | Naturaleza, elfos, bestias, bosques |

---

## Arquitectura

```
download_mtg.py        → Descarga imágenes via Scryfall API
extract_features.py    → Extrae features con MobileNetV2 (1,280-dim)
ssl_mtg.ipynb          → Notebook principal: EDA + métodos SSL
```

```
mtg/
├── download_mtg.py
├── extract_features.py
├── ssl_mtg.ipynb
├── dataset_mtg/
│   ├── W_White/        # 400 imágenes
│   ├── U_Blue/         # 400 imágenes
│   ├── B_Black/        # 400 imágenes
│   ├── R_Red/          # 400 imágenes
│   └── G_Green/        # 400 imágenes
└── features/
    ├── features.npy    # (2000, 1280)
    ├── labels.npy      # (2000,)
    └── metadata.json
```

---

## Setup

```bash
# Crear y activar el entorno virtual
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# Instalar dependencias
pip install requests beautifulsoup4 Pillow pandas tqdm \
            torch torchvision scikit-learn numpy \
            matplotlib seaborn jupyter nbformat umap-learn ipykernel

# Registrar el venv como kernel de Jupyter
python -m ipykernel install --user --name=mtg-venv --display-name "Python (mtg-venv)"
```

---

## Reproducir el experimento

### Paso 1 — Descargar imágenes

```bash
python download_mtg.py
```

Llama al endpoint de bulk data de [Scryfall API](https://scryfall.com/docs/api/bulk-data), filtra cartas monocolor y descarga la imagen `art_crop` de cada una. Sin API key. El catálogo completo (~120 MB) se cachea localmente en `scryfall_bulk.json`.

- **2,000 imágenes** en total (400 por color)
- Formato: JPEG 224×224 px
- Tiempo estimado: ~10 minutos

### Paso 2 — Extraer features

```bash
python extract_features.py
```

Pasa cada imagen por **MobileNetV2 pre-entrenado en ImageNet** con la cabeza de clasificación removida. Cada imagen produce un vector de 1,280 dimensiones. Guarda `features.npy` y `labels.npy` en `features/`.

- No requiere GPU (CPU es suficiente)
- Tiempo estimado: 2–3 minutos

### Paso 3 — Notebook SSL

```bash
jupyter notebook ssl_mtg.ipynb
```

O abrir directamente en VS Code seleccionando el kernel `Python (mtg-venv)`.

---

## Métodos implementados

| Método | Descripción | Implementación |
|---|---|---|
| **Baseline** | Logistic Regression solo con D_L (10%) | `sklearn.linear_model` |
| **Self-Training** | Agrega pseudo-etiquetas confiables iterativamente | `SelfTrainingClassifier` |
| **Label Propagation** | Propaga etiquetas por grafo KNN, etiquetas fijas | `LabelPropagation` |
| **Label Spreading** | Igual que LP con regularización (parámetro α) | `LabelSpreading` |
| **Oracle** | Logistic Regression con todo D_L + D_U etiquetado | control positivo |

**Escenario**: 10% etiquetado (32 cartas por color), 90% sin etiquetar.

---

## Resultados

| Método | Accuracy | F1 Macro | vs Baseline |
|---|---|---|---|
| Supervisado — D_L (10%) | 0.3625 | 0.3605 | — |
| **Self-Training** | **0.3950** | **0.3942** | ✅ +3.3pp |
| Label Propagation | 0.2150 | 0.1045 | ❌ −14.7pp |
| Label Spreading (α=0.2) | 0.2625 | 0.2420 | ❌ −10.0pp |
| Oracle — D_L + D_U (100%) | 0.4475 | 0.4496 | referencia |

### Hallazgos principales

**Self-Training** es el único método SSL que mejora sobre el baseline, cerrando el 38% de la brecha hacia el oracle (0.033 / 0.086 puntos).

**Label Propagation y Label Spreading** sufren **degradación semi supervisada** — agregar los datos sin etiquetar perjudica el modelo. La causa es visible en el UMAP: los 5 colores no forman clusters separables en el espacio de features de MobileNetV2. Sin estructura de grafo útil, propagar etiquetas por vecindad solo propaga ruido. LP asignó pseudo-etiquetas correctas al 22.3% de D_U; LS al 25.5%.

**El problema es genuinamente difícil**: incluso el oracle alcanza solo 44.75% de accuracy. El arte de MTG es intencionalmente variado dentro de cada color — una carta verde puede tener dragones, paisajes árticos o retratos de guerreros.

### Color más fácil / más difícil (Self-Training)

| Color | F1 | Por qué |
|---|---|---|
| 🟢 Green | 0.48 | Texturas de naturaleza distintivas |
| 🔴 Red | 0.42 | Fuego y tonos cálidos consistentes |
| ⚫ Black | 0.34 | Arte dramático pero compartido con otros colores |
| 🔵 Blue | 0.40 | Paleta acuática reconocible |
| ⚪ White | 0.32 | El más ambiguo — arte luminoso aparece en todos los colores |

---

## Fuentes

- Imágenes: [Scryfall API](https://scryfall.com/docs/api) — uso no comercial / educativo
- Features: [MobileNetV2](https://pytorch.org/vision/stable/models/mobilenetv2.html) pre-entrenado en ImageNet
- Métodos SSL: [scikit-learn semi_supervised](https://scikit-learn.org/stable/modules/semi_supervised.html)
