"""
Extracción de features con MobileNetV2
=======================================
Pasa todas las imágenes del dataset MTG por MobileNetV2 pre-entrenado
y guarda los vectores resultantes en disco.

Resultado:
    features.npy  — matriz (n_imagenes, 1280)
    labels.npy    — vector (n_imagenes,) con índice de color
    metadata.json — mapeo índice → nombre de color y rutas de archivos

Uso:
    python extract_features.py
"""

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
import numpy as np
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# ─── Configuración ────────────────────────────────────────────────────────────

DATASET_DIR = Path("dataset_mtg")
OUTPUT_DIR = Path("features")
BATCH_SIZE = 32
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

COLORES = ["W_White", "U_Blue", "B_Black", "R_Red", "G_Green"]

OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 50)
print("  EXTRACCIÓN DE FEATURES — MobileNetV2")
print("=" * 50)
print(f"  Dataset:  {DATASET_DIR}")
print(f"  Salida:   {OUTPUT_DIR}")
print(f"  Device:   {DEVICE}")

# ─── Modelo ───────────────────────────────────────────────────────────────────
# MobileNetV2 pre-entrenado en ImageNet
# Removemos el clasificador final — solo queremos los features (1280-dim)

print("\nCargando MobileNetV2...")
backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
backbone.classifier = nn.Identity()  # Remover cabeza de clasificación
backbone = backbone.to(DEVICE)
backbone.eval()
print("  ✓ Modelo listo")

# ─── Transformaciones ─────────────────────────────────────────────────────────
# Normalización estándar de ImageNet (requerida para modelos pre-entrenados)

transform = T.Compose(
    [
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# ─── Recolectar rutas e índices de clase ──────────────────────────────────────

print("\nEscaneando dataset...")
rutas = []
etiquetas = []
clase_a_idx = {}

for idx, color_dir in enumerate(COLORES):
    carpeta = DATASET_DIR / color_dir
    if not carpeta.exists():
        print(f"  ✗ No encontrada: {carpeta}")
        continue

    imagenes = sorted(carpeta.glob("*.jpg"))
    clase_a_idx[idx] = color_dir

    for img_path in imagenes:
        rutas.append(img_path)
        etiquetas.append(idx)

    print(f"  {color_dir}: {len(imagenes)} imágenes")

print(f"\n  Total: {len(rutas)} imágenes | {len(COLORES)} clases")

# ─── Extracción por lotes ─────────────────────────────────────────────────────

print("\nExtrayendo features...")
todos_features = []

for i in tqdm(range(0, len(rutas), BATCH_SIZE), desc="  Lotes"):
    batch_rutas = rutas[i : i + BATCH_SIZE]
    batch_imgs = []

    for ruta in batch_rutas:
        try:
            img = Image.open(ruta).convert("RGB")
            batch_imgs.append(transform(img))
        except Exception as e:
            print(f"\n  ✗ Error leyendo {ruta.name}: {e}")
            batch_imgs.append(torch.zeros(3, IMG_SIZE, IMG_SIZE))

    batch_tensor = torch.stack(batch_imgs).to(DEVICE)

    with torch.no_grad():
        features = backbone(batch_tensor)

    todos_features.append(features.cpu().numpy())

features_np = np.vstack(todos_features)  # (n, 1280)
etiquetas_np = np.array(etiquetas, dtype=np.int32)  # (n,)

print(f"\n  Shape features: {features_np.shape}")
print(f"  Shape labels:   {etiquetas_np.shape}")

# ─── Guardar ──────────────────────────────────────────────────────────────────

features_path = OUTPUT_DIR / "features.npy"
labels_path = OUTPUT_DIR / "labels.npy"
meta_path = OUTPUT_DIR / "metadata.json"

np.save(features_path, features_np)
np.save(labels_path, etiquetas_np)

meta = {
    "clase_a_nombre": clase_a_idx,
    "n_imagenes": len(rutas),
    "n_features": features_np.shape[1],
    "clases": COLORES,
    "rutas": [str(r) for r in rutas],
}
with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)

print(f"\n  Guardado en {OUTPUT_DIR}/:")
print(f"    features.npy  {features_np.nbytes / 1e6:.1f} MB")
print(f"    labels.npy    {etiquetas_np.nbytes / 1e3:.1f} KB")
print(f"    metadata.json")
