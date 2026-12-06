import argparse
import csv
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import h5py
import numpy as np
from usearch import compiled


RAIZ = Path(__file__).resolve().parent
DATASETS = [
    RAIZ / "datasets" / "fashion-mnist-784-euclidean.hdf5",
    RAIZ / "datasets" / "sift-128-euclidean.hdf5",
]
COLUMNAS = [
    "dataset", "algoritmo", "vectores", "dimensiones", "consultas", "k",
    "parametros", "ronda", "aciertos", "vecinos_esperados",
    "recall_pct", "tiempo_indizado_s", "tiempo_consulta_promedio_ms",
]


def convertir(matriz, dtype, nombre):
    if dtype == "f32":
        return np.asarray(matriz, dtype=np.float32, order="C")

    if matriz.size == 0 or not (0 <= matriz.min() <= matriz.max() <= 255):
        raise ValueError(f"{nombre} debe contener coordenadas entre 0 y 255")
    resultado = np.asarray(matriz, dtype=np.uint8, order="C")
    if not np.array_equal(matriz, resultado):
        raise ValueError(f"{nombre} contiene coordenadas fraccionarias")
    return resultado


def medir_dataset(ruta, args):
    q, k = args.consultas, args.k
    es_vamana = args.motor == "vamana"
    algoritmo = "USearch-Vamana" if es_vamana else "USearch-HNSW"
    tipo = compiled.ScalarKind.U8 if args.dtype == "u8" else compiled.ScalarKind.F32

    with h5py.File(ruta, "r") as archivo:
        if archivo.attrs.get("distance") not in ("euclidean", b"euclidean"):
            raise ValueError(f"{ruta.name} debe usar distancia euclidiana")
        base = convertir(archivo["train"][:], args.dtype, ruta.name)
        consultas = convertir(archivo["test"][:q], args.dtype, ruta.name)
        vecinos_exactos = archivo["neighbors"][:q, :k]

    n, dimensiones = base.shape
    if consultas.shape != (q, dimensiones) or vecinos_exactos.shape != (q, k):
        raise ValueError(f"{ruta.name} no contiene suficientes consultas o vecinos exactos")
    if np.any((vecinos_exactos < 0) | (vecinos_exactos >= n)):
        raise ValueError(f"{ruta.name} contiene IDs de referencia fuera de la base")

    ids = np.arange(n, dtype=np.uint64)
    consultas = [consultas[i:i + 1] for i in range(q)]
    exactos = [set(fila.tolist()) for fila in vecinos_exactos]
    opciones_indizado = {"copy": True, "threads": 1, "dtype": tipo}
    if es_vamana:
        opciones_indizado["alfa_vamana"] = args.alfa_vamana

    print(f"\n{ruta.name} | {n:,} vectores | {dimensiones} dimensiones", flush=True)
    print(f"Construyendo {algoritmo}...", flush=True)

    inicio = perf_counter_ns()
    indice = compiled.Index(
        ndim=dimensiones,
        metric_kind=compiled.MetricKind.L2sq,
        dtype=tipo,
        connectivity=args.conectividad,
        expansion_add=args.ef_construccion,
        expansion_search=args.ef_busqueda[0],
    )
    indice.add_many(ids, base, **opciones_indizado)
    indizado_s = (perf_counter_ns() - inicio) / 1e9

    if len(indice) != n:
        raise RuntimeError(f"{ruta.name} indizó {len(indice):,} de {n:,} vectores")

    for ef in dict.fromkeys(args.ef_busqueda):
        indice.expansion_search = ef
        if es_vamana:
            parametros = (
                f"alpha={args.alfa_vamana} | R={args.conectividad} | "
                f"L_construccion={args.ef_construccion} | L_busqueda={ef}"
            )
        else:
            parametros = (
                f"M={args.conectividad} | efConstruction={args.ef_construccion} | efSearch={ef}"
            )
        parametros += f" | dtype={args.dtype} | hilos=1"

        for ronda in range(1, args.repeticiones + 1):
            respuestas = []
            tiempo_consulta_ns = 0
            for consulta in consultas:
                inicio = perf_counter_ns()
                respuesta = indice.search_many(
                    consulta, count=k, exact=False, threads=1, dtype=tipo,
                )
                tiempo_consulta_ns += perf_counter_ns() - inicio
                respuestas.append(respuesta)

            aciertos = 0
            for (claves, _, cantidades, _, _), verdaderos in zip(respuestas, exactos):
                cantidad = int(cantidades[0])
                if not 0 <= cantidad <= k:
                    raise RuntimeError(f"{ruta.name} devolvió una cantidad inválida")
                encontrados = set(claves[0, :cantidad].tolist())
                if len(encontrados) != cantidad or any(i < 0 or i >= n for i in encontrados):
                    raise RuntimeError(f"{ruta.name} devolvió IDs inválidos")
                aciertos += len(encontrados & verdaderos)

            esperados = q * k
            recall_pct = 100 * aciertos / esperados
            consulta_ms = tiempo_consulta_ns / q / 1e6

            print(
                f"{parametros} | Ronda {ronda}\n"
                f"Recall@{k}={recall_pct:.2f}% ({aciertos:,}/{esperados:,}) | "
                f"Indizado={indizado_s:.3f} s | "
                f"Consulta media ({q})={consulta_ms:.6f} ms",
                flush=True,
            )
            yield [
                ruta.stem, algoritmo, n, dimensiones, q, k,
                parametros, ronda, aciertos, esperados,
                recall_pct, indizado_s, consulta_ms,
            ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motor", choices=["hnsw", "vamana"], default="hnsw")
    parser.add_argument("--dtype", choices=["f32", "u8"])
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--salida", type=Path)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--consultas", type=int, default=50)
    parser.add_argument("--repeticiones", type=int, default=1)
    parser.add_argument("--conectividad", type=int)
    parser.add_argument("--ef-construccion", type=int)
    parser.add_argument("--ef-busqueda", type=int, nargs="+")
    parser.add_argument("--alfa-vamana", type=float, default=1.03)
    args = parser.parse_args()

    if args.motor == "vamana":
        valores = {"dtype": "u8", "conectividad": 19, "ef_construccion": 22, "ef_busqueda": [254]}
    else:
        valores = {"dtype": "f32", "conectividad": 6, "ef_construccion": 40, "ef_busqueda": [320]}
    for nombre, valor in valores.items():
        if getattr(args, nombre) is None:
            setattr(args, nombre, valor)

    if min(args.k, args.consultas, args.repeticiones, args.ef_construccion) < 1:
        parser.error("k, consultas, repeticiones y expansión de construcción deben ser positivos")
    if args.conectividad < 2:
        parser.error("La conectividad debe ser al menos 2")
    if any(ef < args.k for ef in args.ef_busqueda):
        parser.error("Cada expansión de búsqueda debe ser mayor o igual a k")
    if args.motor == "vamana" and (
        args.dtype != "u8" or not np.isfinite(args.alfa_vamana) or args.alfa_vamana < 1
    ):
        parser.error("Vamana requiere dtype u8 y un alfa finito mayor o igual a 1")

    version_instalada = version("usearch")
    if version_instalada != "2.26.6":
        parser.error(f"Usa el entorno .venv-usearch-vamana. Se cargó USearch {version_instalada}")
    print(f"USearch {version_instalada} | {compiled.__file__}", flush=True)

    rutas = [args.dataset] if args.dataset else DATASETS
    fecha = datetime.now().strftime("%Y%m%d_%H%M%S")
    salida = args.salida or (
        RAIZ / "resultados" / f"usearch_{args.motor}_{args.dtype}_k{args.k}_q{args.consultas}_{fecha}.csv"
    )

    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open("x", newline="", encoding="utf-8") as archivo:
        writer = csv.writer(archivo)
        writer.writerow(COLUMNAS)
        for ruta in rutas:
            for fila in medir_dataset(ruta, args):
                writer.writerow(fila)
                archivo.flush()

    print(f"\nResultados: {salida.resolve()}")


if __name__ == "__main__":
    main()
