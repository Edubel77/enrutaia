"""Verifica la integridad de los splits limpios de EnrutaIA (criterio de la Entrega 2).

Uso:  python -m src.verificar_datos
"""
import hashlib
from pathlib import Path

import pandas as pd

from src.limpieza import normalizar

MD5_ESPERADO = {
    "train":      "cc0ff7796f8e1d1df56862a9f708d521",
    "validation": "ba68845308293612e717aa7c1a55887c",
    "test":       "4aa30d7940052535f5646e420cf8cd48",
}
RUTA_DATOS = Path(__file__).resolve().parent.parent / "data" / "limpio"
N_DOMINIOS = 18


def md5_archivo(ruta: Path) -> str:
    return hashlib.md5(Path(ruta).read_bytes()).hexdigest()


def verificar(ruta: Path = RUTA_DATOS) -> list:
    """Devuelve la lista de problemas encontrados. Lista vacía = datos correctos."""
    problemas = []

    # 1) Los archivos son exactamente los esperados
    for split, esperado in MD5_ESPERADO.items():
        real = md5_archivo(ruta / f"{split}.csv")
        if real != esperado:
            problemas.append(f"{split}.csv cambió: md5 {real} (esperado {esperado})")

    datos = {s: pd.read_csv(ruta / f"{s}.csv") for s in MD5_ESPERADO}
    norm = {s: d["text"].map(normalizar) for s, d in datos.items()}

    # 2) Sin fugas entre splits
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        compartidos = set(norm[a]) & set(norm[b])
        if compartidos:
            problemas.append(f"{len(compartidos)} textos compartidos entre {a} y {b}")

    # 3) Sin duplicados internos y con los 18 dominios en cada split
    for split, d in datos.items():
        if norm[split].duplicated().any():
            problemas.append(f"{split} tiene {norm[split].duplicated().sum()} duplicados internos")
        if d["dominio"].nunique() != N_DOMINIOS:
            problemas.append(f"{split} tiene {d['dominio'].nunique()} dominios (esperados {N_DOMINIOS})")

    return problemas


if __name__ == "__main__":
    encontrados = verificar()
    if encontrados:
        print("PROBLEMAS EN LOS DATOS:")
        for p in encontrados:
            print(" -", p)
        raise SystemExit(1)
    print("OK: los 3 splits son los esperados, sin fugas, sin duplicados y con 18 dominios cada uno.")
