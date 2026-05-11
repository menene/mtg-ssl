"""
Descarga de imágenes de cartas MTG via Scryfall API
====================================================
Sin API key. Sin scraping. Un solo JSON con todo el catálogo.

Estrategia:
  1. Descargar el bulk data de Scryfall (JSON con ~30k cartas)
  2. Filtrar cartas de UN solo color (W, U, B, R, G)
  3. Descargar la imagen 'art_crop' de cada carta
  4. Organizar por color en carpetas

Uso:
    pip install requests Pillow tqdm
    python download_mtg.py

Documentación Scryfall:
    https://scryfall.com/docs/api/bulk-data
    https://scryfall.com/docs/api/images
"""

import requests
import json
import time
import io
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# ─── Configuración ────────────────────────────────────────────────────────────

OUTPUT_DIR = Path("dataset_mtg")
BULK_CACHE = Path("scryfall_bulk.json")  # Cache local para no re-descargar

COLORES = {
    "W": "White",  # Blanco  — ángeles, caballeros
    "U": "Blue",  # Azul    — magos, ilusiones
    "B": "Black",  # Negro   — no-muertos, demonios
    "R": "Red",  # Rojo    — dragones, goblins
    "G": "Green",  # Verde   — elfos, bestias
}

# Cartas por color (None = todas las disponibles)
# Para SSL recomendamos 300-500 por color: suficiente variedad,
# manejable en tiempo de descarga (~10 min total)
MAX_POR_COLOR = 400

IMG_SIZE = (224, 224)  # Estándar para modelos pre-entrenados (MobileNet, ResNet)

HEADERS = {"User-Agent": "ssl-mtg-classifier/1.0 (educational project)"}

# Scryfall pide respetar 50-100ms entre requests
SLEEP_ENTRE_REQUESTS = 0.08

# ─── Paso 1: Obtener URL del bulk data ────────────────────────────────────────


def obtener_url_bulk() -> str:
    """Consulta el endpoint de bulk-data y devuelve la URL del archivo 'default_cards'."""
    print("Consultando Scryfall bulk-data endpoint...")
    resp = requests.get(
        "https://api.scryfall.com/bulk-data", headers=HEADERS, timeout=15
    )
    resp.raise_for_status()

    data = resp.json()
    for item in data["data"]:
        if item["type"] == "default_cards":
            size_bytes = item.get("compressed_size") or item.get("size", 0)
            size_mb = size_bytes / 1_000_000
            print(f"  Archivo: {item['name']}")
            if size_mb > 0:
                print(f"  Tamaño:  ~{size_mb:.0f} MB")
            print(f"  URL:     {item['download_uri']}")
            return item["download_uri"]

    raise ValueError("No se encontró el bulk data 'default_cards' en la API.")


# ─── Paso 2: Descargar y cachear el bulk data ─────────────────────────────────


def descargar_bulk(url: str) -> list[dict]:
    """
    Descarga el JSON completo de cartas (~30k cartas, ~120 MB descomprimido).
    Guarda en cache local para no re-descargar si ya existe.
    """
    if BULK_CACHE.exists():
        print(
            f"\nUsando cache local: {BULK_CACHE} ({BULK_CACHE.stat().st_size / 1e6:.1f} MB)"
        )
        with open(BULK_CACHE, "r", encoding="utf-8") as f:
            return json.load(f)

    print(f"\nDescargando bulk data (puede tardar 1-2 minutos)...")
    resp = requests.get(url, headers=HEADERS, stream=True, timeout=120)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    datos = bytearray()

    with tqdm(total=total, unit="B", unit_scale=True, desc="  Descargando") as barra:
        for chunk in resp.iter_content(chunk_size=65536):
            datos.extend(chunk)
            barra.update(len(chunk))

    cartas = json.loads(datos.decode("utf-8"))
    print(f"  Total cartas en el catálogo: {len(cartas):,}")

    # Guardar cache
    with open(BULK_CACHE, "w", encoding="utf-8") as f:
        json.dump(cartas, f)
    print(f"  Cache guardado en: {BULK_CACHE}")

    return cartas


# ─── Paso 3: Filtrar cartas por color ─────────────────────────────────────────


def filtrar_cartas(cartas: list[dict]) -> dict[str, list[dict]]:
    """
    Filtra cartas de UN solo color con imagen art_crop disponible.
    Excluye: multicolor, incoloras, tokens, cartas sin imagen.
    """
    print("\nFiltrando cartas por color...")
    seleccion = {c: [] for c in COLORES}

    for carta in cartas:
        # Solo cartas con imagen art_crop
        image_uris = carta.get("image_uris", {})
        if not image_uris.get("art_crop"):
            continue

        # Solo cartas físicas (excluir tokens, emblemas, etc.)
        layout = carta.get("layout", "")
        if layout in ("token", "emblem", "art_series"):
            continue

        colores = carta.get("colors", [])

        # Solo cartas de UN único color
        if len(colores) != 1:
            continue

        color = colores[0]
        if color not in COLORES:
            continue

        seleccion[color].append(
            {
                "id": carta["id"],
                "name": carta["name"],
                "set": carta.get("set", ""),
                "art_url": image_uris["art_crop"],
                "color": color,
                "color_name": COLORES[color],
            }
        )

    print("\n  Cartas disponibles por color (mono-color con art_crop):")
    for color, nombre in COLORES.items():
        print(f"    {color} ({nombre}): {len(seleccion[color]):,} cartas")

    # Limitar por MAX_POR_COLOR
    if MAX_POR_COLOR:
        import random

        random.seed(42)
        for color in COLORES:
            if len(seleccion[color]) > MAX_POR_COLOR:
                seleccion[color] = random.sample(seleccion[color], MAX_POR_COLOR)

        print(f"\n  Usando {MAX_POR_COLOR} cartas por color (muestra aleatoria):")
        for color, nombre in COLORES.items():
            print(f"    {color} ({nombre}): {len(seleccion[color])} cartas")

    return seleccion


# ─── Paso 4: Descargar imágenes ───────────────────────────────────────────────


def descargar_imagen(url: str, destino: Path) -> bool:
    """Descarga la imagen art_crop y la redimensiona a IMG_SIZE."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()

        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img = img.resize(IMG_SIZE, Image.LANCZOS)
        img.save(destino, "JPEG", quality=92)
        return True
    except Exception:
        return False


def descargar_dataset(seleccion: dict[str, list[dict]]):
    """Descarga todas las imágenes organizadas por color."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    total_cartas = sum(len(v) for v in seleccion.values())
    print(f"\nDescargando {total_cartas} imágenes en {OUTPUT_DIR}/")
    print(f"Tamaño estimado: ~{total_cartas * 0.08:.0f} MB\n")

    errores = 0
    descargadas = 0
    metadata = []

    for color, nombre in COLORES.items():
        dir_color = OUTPUT_DIR / f"{color}_{nombre}"
        dir_color.mkdir(exist_ok=True)

        cartas_color = seleccion[color]
        print(f"[{color}] {nombre} — {len(cartas_color)} cartas")

        for carta in tqdm(cartas_color, desc=f"  {nombre}", leave=False):
            destino = dir_color / f"{carta['id']}.jpg"

            if destino.exists():
                descargadas += 1
                continue

            ok = descargar_imagen(carta["art_url"], destino)

            if ok:
                descargadas += 1
                metadata.append(
                    {
                        "archivo": str(destino),
                        "color": color,
                        "color_name": nombre,
                        "nombre": carta["name"],
                        "set": carta["set"],
                    }
                )
            else:
                errores += 1

            time.sleep(SLEEP_ENTRE_REQUESTS)

    # Guardar metadata como CSV
    import csv

    meta_path = OUTPUT_DIR / "metadata.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["archivo", "color", "color_name", "nombre", "set"]
        )
        writer.writeheader()
        writer.writerows(metadata)

    print(f"\n{'='*50}")
    print(f"  Descarga completada")
    print(f"  Imágenes descargadas: {descargadas}/{total_cartas}")
    print(f"  Errores:              {errores}")
    print(f"  Metadata guardada en: {meta_path}")
    print(f"  Dataset en:           {OUTPUT_DIR.absolute()}")


# ─── Paso 5: Verificación rápida ─────────────────────────────────────────────


def verificar():
    """Muestra resumen del dataset descargado."""
    print(f"\n{'='*50}")
    print("  VERIFICACIÓN DEL DATASET")
    print(f"{'='*50}")

    total = 0
    for d in sorted(OUTPUT_DIR.iterdir()):
        if d.is_dir():
            n = len(list(d.glob("*.jpg")))
            total += n
            print(f"  {d.name}: {n} imágenes")

    print(f"\n  Total: {total} imágenes")

    if total > 0:
        print("\n  ✓ Dataset listo.")
    else:
        print("\n  ✗ No se descargó nada. Revisa los errores.")


# ─── Main ─────────────────────────────────────────────────────────────────────


def main():
    print("=" * 50)
    print("  MTG ART DOWNLOADER — via Scryfall API")
    print("=" * 50)
    print(f"  Colores: {', '.join(f'{k} ({v})' for k, v in COLORES.items())}")
    print(f"  Cartas por color: {MAX_POR_COLOR}")
    print(f"  Tamaño de imagen: {IMG_SIZE[0]}x{IMG_SIZE[1]} px")

    # 1. URL del bulk data
    bulk_url = obtener_url_bulk()

    # 2. Descargar / cargar desde cache
    cartas = descargar_bulk(bulk_url)

    # 3. Filtrar
    seleccion = filtrar_cartas(cartas)

    # 4. Confirmar antes de descargar imágenes
    total = sum(len(v) for v in seleccion.values())
    print(f"\nSe descargarán {total} imágenes (~{total * 0.08:.0f} MB).")
    confirm = input("¿Continuar? (s/n): ").strip().lower()
    if confirm != "s":
        print("Cancelado.")
        return

    # 5. Descargar
    descargar_dataset(seleccion)

    # 6. Verificar
    verificar()


if __name__ == "__main__":
    main()
