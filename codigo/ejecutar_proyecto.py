#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Punto de entrada del proyecto: procesa CSV nuevos o reutiliza un corpus procesado."""
import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd

PALETAS = ["viridis", "cividis", "plasma", "inferno"]


def read_csv(path: Path):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False)


def main():
    p = argparse.ArgumentParser(
        description="Compara imagen proyectada por la DMO frente a la imagen percibida."
    )
    p.add_argument("--csv", required=True, help="CSV de entrada o corpus ya procesado.")
    p.add_argument("--col-texto", required=True)
    p.add_argument("--col-fuente", required=True)
    p.add_argument("--dmo", required=True)
    p.add_argument("--idioma", required=True, choices=["es", "en", "fr"])
    p.add_argument("--titulo", required=True)
    p.add_argument("--paleta", required=True, choices=PALETAS)
    p.add_argument("--salida", default="salida_demostracion")
    p.add_argument("--modelo-sentimiento", default="cardiffnlp/twitter-xlm-roberta-base-sentiment")
    p.add_argument("--modelo-semantico", default=None)
    p.add_argument("--contaminacion", type=float, default=0.05)
    p.add_argument("--topicos", type=int, default=5)
    p.add_argument("--max-puntos", type=int, default=0)
    p.add_argument(
        "--reutilizar-procesado", action="store_true",
        help="Omite limpieza, outliers, sentimiento y tópicos; usa el CSV procesado indicado en --csv."
    )
    p.add_argument(
        "--carpeta-resultados", default=None,
        help="Carpeta donde están las asignaciones de tópicos; por defecto es la carpeta de salida."
    )
    a = p.parse_args()

    root = Path(__file__).resolve().parent
    csv = Path(a.csv).expanduser().resolve()
    if not csv.exists():
        p.error(f"No existe el CSV: {csv}")
    out = Path(a.salida).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = read_csv(csv)
    for col in (a.col_texto, a.col_fuente):
        if col not in raw.columns:
            p.error(f"No existe la columna '{col}'. Disponibles: {list(raw.columns)}")
    src = raw[a.col_fuente].fillna("").astype(str).str.strip()
    if not src.str.casefold().eq(a.dmo.casefold()).any():
        p.error(f"No se encontró la DMO '{a.dmo}'. Fuentes disponibles: {sorted(src.unique().tolist())}")
    if not (src.str.casefold() != a.dmo.casefold()).any():
        p.error("El CSV debe contener al menos una fuente de percepción además de la DMO.")

    dash = root / "dashboard_integrado.py"
    if not dash.exists():
        p.error(f"No se encontró dashboard_integrado.py junto a este programa: {dash}")

    if a.reutilizar_procesado:
        required = {"id_registro", "sentimiento", "polaridad", "es_outlier", "tokens"}
        missing = required - set(raw.columns)
        if missing:
            p.error("El modo de reutilización requiere un corpus procesado. Faltan columnas: " + ", ".join(sorted(missing)))
        corpus = csv
        print(f"[1/1] Reutilizando corpus procesado: {len(raw):,} registros. No se recalcula sentimiento ni detección de outliers.")
        results_dir = Path(a.carpeta_resultados).expanduser().resolve() if a.carpeta_resultados else out
    else:
        proc = root / "procesamiento_autonomo_integrado.py"
        if not proc.exists():
            p.error(f"No se encontró procesamiento_autonomo_integrado.py junto a este programa: {proc}")
        cmd = [sys.executable, str(proc), "--csv", str(csv),
               "--col-texto", a.col_texto, "--col-fuente", a.col_fuente,
               "--dmo", a.dmo, "--idioma", a.idioma, "--salida", str(out),
               "--contaminacion", str(a.contaminacion), "--topicos", str(a.topicos),
               "--modelo-sentimiento", a.modelo_sentimiento]
        print("[1/2] Procesando el CSV nuevo desde cero...")
        subprocess.run(cmd, check=True)
        corpus = out / "corpus_procesado_autonomo.csv"
        if not corpus.exists():
            raise SystemExit("No se generó el corpus procesado.")
        topics = out / "asignacion_topicos_autonomos.csv"
        if topics.exists():
            try:
                t = read_csv(topics)
            except pd.errors.EmptyDataError:
                t = pd.DataFrame(columns=["id_registro", "topico_dominante", "sentimiento_topico"])
            for sentiment in ("positivo", "negativo"):
                if {"sentimiento_topico", "id_registro", "topico_dominante"}.issubset(t.columns):
                    part = t.loc[t["sentimiento_topico"].astype(str).str.casefold().eq(sentiment),
                                 ["id_registro", "topico_dominante"]]
                else:
                    part = pd.DataFrame(columns=["id_registro", "topico_dominante"])
                part.to_csv(out / f"asignacion_topicos_{sentiment}_percepcion.csv", index=False, encoding="utf-8-sig")
        results_dir = out

    cmd2 = [sys.executable, str(dash), "--csv", str(corpus),
            "--col-texto", a.col_texto, "--col-fuente", a.col_fuente,
            "--dmo", a.dmo, "--idioma", a.idioma, "--titulo", a.titulo,
            "--paleta", a.paleta, "--carpeta-resultados", str(results_dir),
            "--salida", str(out / "dashboard_comparativo.html"),
            "--max-puntos", str(a.max_puntos)]
    if a.modelo_semantico:
        cmd2 += ["--modelo-semantico", a.modelo_semantico]
    print("[2/2] Generando dashboard interactivo...")
    subprocess.run(cmd2, check=True)
    print("TERMINADO. Dashboard:", out / "dashboard_comparativo.html")


if __name__ == "__main__":
    main()
