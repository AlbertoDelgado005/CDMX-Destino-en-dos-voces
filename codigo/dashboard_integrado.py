#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CDMX: Destino en dos voces
Dashboard local para comparar imagen institucional (DMO) e imagen percibida.

Reutiliza los resultados existentes de sentimiento y tópicos. No reentrena
clasificadores ni modelos NMF. Los n-gramas se calculan exclusivamente sobre
los registros marcados como outliers en el corpus principal.

La similitud semántica requiere SentenceTransformers y un modelo multilingüe
descargado previamente. Si no se proporciona un modelo local, el tablero
muestra explícitamente un indicador léxico TF-IDF como análisis provisional.
"""
from __future__ import annotations

import argparse
import html
import re
import warnings
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PALETTES = {
    "viridis": "Viridis",
    "cividis": "Cividis",
    "plasma": "Plasma",
    "inferno": "Inferno",
}
TOPIC_LABELS = {}  # Etiquetas genéricas para corpus nuevos.

CONCEPTO_PRECIO = (
    "precio valor costo caro barato costoso económico vale la pena "
    "relación calidad precio tarifas entrada boleto gasto presupuesto"
)

def parse_args():
    p = argparse.ArgumentParser(
        description="Dashboard de imagen proyectada (DMO) frente a imagen percibida."
    )
    p.add_argument("--csv", required=True, help="Ruta del corpus unificado.")
    p.add_argument("--col-texto", required=True, help="Columna del comentario.")
    p.add_argument("--col-fuente", required=True, help="Columna de procedencia.")
    p.add_argument("--dmo", required=True, help="Etiqueta de la fuente institucional.")
    p.add_argument("--idioma", required=True, help="Idioma principal, por ejemplo es.")
    p.add_argument("--titulo", required=True, help="Título del dashboard.")
    p.add_argument("--paleta", required=True, choices=PALETTES, help="Paleta accesible.")
    p.add_argument("--salida", default="CDMX_Destino_en_dos_voces_v2.html")
    p.add_argument(
        "--carpeta-resultados",
        default="resultados/Punto_4_Topicos_Corregido",
        help="Carpeta con las asignaciones y palabras de tópicos corregidas.",
    )
    p.add_argument(
        "--modelo-semantico",
        default=None,
        help="Ruta local de un modelo SentenceTransformers multilingüe ya descargado.",
    )
    p.add_argument("--max-puntos", type=int, default=0, help="Máximo de puntos del explorador; 0 muestra todos los registros.")
    return p.parse_args()

def read_csv(path: Path, **kwargs):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, **kwargs)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False, **kwargs)

def bool_series(s):
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(
        ["true", "1", "si", "sí", "yes", "y"]
    )

def safe_text(s):
    return s.fillna("").astype(str).str.strip()

def load_topic_assignments(df, results_dir):
    """Carga asignaciones NMF corregidas y las une por id_registro."""
    positive_path = results_dir / "asignacion_topicos_positivo_percepcion.csv"
    negative_path = results_dir / "asignacion_topicos_negativo_percepcion.csv"
    frames = []
    for path, sentiment in ((positive_path, "positivo"), (negative_path, "negativo")):
        if not path.exists():
            warnings.warn(f"No se encontró el archivo de tópicos: {path}")
            continue
        part = read_csv(path)
        needed = {"id_registro", "topico_dominante"}
        if not needed.issubset(part.columns):
            warnings.warn(f"Columnas insuficientes en {path.name}; se omite.")
            continue
        part = part[["id_registro", "topico_dominante"]].copy()
        part = part.rename(columns={"topico_dominante": "topico_modelado"})
        part["id_registro"] = part["id_registro"].astype(str)
        part["sentimiento_topico"] = sentiment
        part["topico_modelado"] = pd.to_numeric(
            part["topico_modelado"], errors="coerce"
        )
        frames.append(part)
    if not frames or "id_registro" not in df.columns:
        df["topico_modelado"] = np.nan
        df["etiqueta_topico"] = "Sin tópico asignado"
        return df
    topics = pd.concat(frames, ignore_index=True)
    topics = topics.drop_duplicates("id_registro", keep="last")
    result = df.copy()
    result["id_registro"] = result["id_registro"].astype(str)
    # El corpus principal ya puede contener topico_dominante; usamos un
    # nombre independiente para evitar colisiones al unir las asignaciones NMF.
    result = result.drop(columns=["topico_modelado", "sentimiento_topico"], errors="ignore")
    result = result.merge(topics, on="id_registro", how="left", validate="one_to_one")
    result["sentimiento_topico"] = result["sentimiento_topico"].fillna("")
    def label(row):
        if pd.isna(row["topico_modelado"]):
            return "Sin tópico asignado"
        key = (row["sentimiento_topico"], int(row["topico_modelado"]))
        return TOPIC_LABELS.get(key, f"Tópico {row['sentimiento_topico']} {int(row['topico_modelado'])}")
    result["etiqueta_topico"] = result.apply(label, axis=1)
    return result

SPANISH_STOPWORDS = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuando", "de", "del", "desde", "donde", "durante", "e",
    "el", "ella", "ellas", "ello", "ellos", "en", "entre", "era", "erais",
    "eran", "eras", "eres", "es", "esa", "esas", "ese", "eso", "esos", "esta",
    "estaba", "estaban", "estado", "estamos", "estan", "estar", "estas", "este",
    "esto", "estos", "fue", "fueron", "ha", "habia", "han", "hasta", "hay", "la",
    "las", "le", "les", "lo", "los", "mas", "me", "mi", "mis", "muy", "no",
    "nos", "o", "os", "otra", "otras", "otro", "otros", "para", "pero", "poco",
    "por", "porque", "que", "quien", "se", "ser", "si", "sin", "sobre", "son",
    "su", "sus", "tambien", "te", "tiene", "tienen", "todo", "todos", "tu", "un",
    "una", "uno", "unos", "unas", "y", "ya", "cp", "cr", "https", "http", "www"
}

def clean_ngram_tokens(value):
    """Quita residuos, tokens de <=2 caracteres y stopwords antes de contar."""
    raw = str(value or "").lower().split()
    cleaned = []
    for token in raw:
        token = token.strip("_-/\\|.,;:!?()[]{}<>\"'`“”‘’")
        if len(token) < 3 or not re.fullmatch(r"[a-záéíóúüñ]+", token):
            continue
        if token in SPANISH_STOPWORDS:
            continue
        cleaned.append(token)
    return " ".join(cleaned)

def build_ngram_table(outliers, token_col="tokens", source_col="fuente", top_n=20):
    """Calcula n-gramas solo en outliers tras filtrar residuos lingüísticos."""
    records = []
    for source, group in outliers.groupby(source_col):
        docs = safe_text(group[token_col]).map(clean_ngram_tokens)
        docs = docs[docs.str.len() > 0]
        if len(docs) < 2:
            continue
        for n in (1, 2, 3):
            try:
                vec = CountVectorizer(
                    ngram_range=(n, n), token_pattern=r"(?u)\b[a-záéíóúüñ]{3,}\b",
                    min_df=1, max_features=20000
                )
                matrix = vec.fit_transform(docs)
                counts = np.asarray(matrix.sum(axis=0)).ravel()
                terms = vec.get_feature_names_out()
                order = np.argsort(counts)[::-1][:top_n]
                for idx in order:
                    if counts[idx] > 0:
                        records.append({
                            "fuente": source,
                            "tipo": {1: "Unigrama", 2: "Bigrama", 3: "Trigrama"}[n],
                            "ngrama": terms[idx],
                            "frecuencia": int(counts[idx]),
                        })
            except ValueError:
                continue
    return pd.DataFrame(records)

def make_empty_figure(title, message):
    fig = go.Figure()
    fig.add_annotation(text=message, x=.5, y=.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=14))
    fig.update_layout(title=title, template="plotly_white", height=360)
    return fig

def semantic_scores(texts, model_path, cache_path=None):
    """
    Calcula embeddings locales, similitud con precio/valor/costo y devuelve
    los vectores para comparar semánticamente DMO y percepción.
    Conserva caché para no recalcular embeddings si el corpus no cambia.
    """
    if not model_path:
        return None, None, "No se indicó --modelo-semantico; se muestra TF-IDF provisional."
    try:
        from sentence_transformers import SentenceTransformer
        texts_hash = hashlib.sha256(
            ("\n".join(texts) + "|" + str(model_path)).encode("utf-8")
        ).hexdigest()
        embeddings = None
        if cache_path and Path(cache_path).exists():
            try:
                cached = np.load(cache_path, allow_pickle=False)
                if str(cached["key"].item()) == texts_hash:
                    embeddings = cached["embeddings"]
                    print(f"Embeddings reutilizados desde caché: {cache_path}")
            except Exception:
                embeddings = None
        if embeddings is None:
            model = SentenceTransformer(model_path, local_files_only=True)
            embeddings = model.encode(
                texts, batch_size=64, show_progress_bar=True,
                convert_to_numpy=True, normalize_embeddings=True
            )
            if cache_path:
                Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_path, key=texts_hash, embeddings=embeddings)
                print(f"Embeddings guardados en caché: {cache_path}")
        model = SentenceTransformer(model_path, local_files_only=True)
        concept_embedding = model.encode(
            ["precio, valor y costo de una experiencia turística: " + CONCEPTO_PRECIO],
            convert_to_numpy=True, normalize_embeddings=True
        )[0]
        scores = np.dot(embeddings, concept_embedding)
        return scores, embeddings, f"Similitud semántica contextual con modelo local: {model_path}"
    except Exception as exc:
        return None, None, (
            "No fue posible cargar el modelo semántico local. "
            f"Se conserva TF-IDF provisional. Detalle: {exc}"
        )


def main():
    a = parse_args()
    csv_path = Path(a.csv)
    if not csv_path.exists():
        raise SystemExit(f"No se encontró el corpus: {csv_path}")
    df = read_csv(csv_path)
    for col in (a.col_texto, a.col_fuente):
        if col not in df.columns:
            raise SystemExit(f"No existe la columna requerida: {col}")
    df = df.copy()
    df[a.col_texto] = safe_text(df[a.col_texto])
    df[a.col_fuente] = safe_text(df[a.col_fuente])
    df = df[df[a.col_texto].ne("") & df[a.col_fuente].ne("")].copy()
    if "id_registro" not in df.columns:
        df["id_registro"] = df.index.astype(str)
    df["id_registro"] = df["id_registro"].astype(str)
    df["universo"] = np.where(
        df[a.col_fuente].str.casefold() == a.dmo.casefold(),
        "Imagen proyectada (DMO)", "Imagen percibida"
    )
    if "sentimiento" not in df:
        df["sentimiento"] = "No disponible"
    df["sentimiento"] = safe_text(df["sentimiento"]).replace("", "No disponible")
    if "polaridad" not in df:
        df["polaridad"] = np.nan
    df["polaridad"] = pd.to_numeric(df["polaridad"], errors="coerce")
    if "es_outlier" not in df:
        df["es_outlier"] = False
    df["es_outlier"] = bool_series(df["es_outlier"])
    if "tokens" not in df:
        df["tokens"] = df[a.col_texto].str.lower()
    df["tokens"] = safe_text(df["tokens"])

    results_dir = Path(a.carpeta_resultados)
    df = load_topic_assignments(df, results_dir)
    # Los tópicos NMF fueron modelados solo para percepción y se unen por ID.
    # No se asignan artificialmente tópicos NMF a los registros institucionales.
    df.loc[df["universo"] == "Imagen proyectada (DMO)", "etiqueta_topico"] = (
        "Contenido institucional (sin NMF)"
    )
    normal = df.loc[~df["es_outlier"]].copy()
    outliers = df.loc[df["es_outlier"]].copy()

    n = len(df)
    n_dmo = int((df["universo"] == "Imagen proyectada (DMO)").sum())
    n_per = n - n_dmo
    pct_dmo = 100 * n_dmo / max(n, 1)
    pct_per = 100 * n_per / max(n, 1)

    # 1. Outliers: conteo por fuente y n-gramas calculados solo en outliers.
    out_counts = (df.groupby([a.col_fuente, "es_outlier"]).size()
                  .rename("registros").reset_index())
    out_counts["tipo"] = np.where(out_counts["es_outlier"], "Atípico", "No atípico")
    fig_out = px.bar(
        out_counts, x=a.col_fuente, y="registros", color="tipo",
        barmode="stack", title="Registros atípicos y no atípicos por fuente",
        color_discrete_sequence=["#9AA7B5", "#E07A5F"]
    )
    fig_out.update_layout(template="plotly_white", xaxis_title="Fuente")
    # Tasa de atipicidad dentro de cada fuente: permite comparar tamaños distintos.
    out_pct = (df.groupby(a.col_fuente)["es_outlier"].mean()
               .mul(100).rename("porcentaje_atipico").reset_index())
    fig_out_pct = px.bar(
        out_pct, x=a.col_fuente, y="porcentaje_atipico", text="porcentaje_atipico",
        title="Porcentaje de registros atípicos dentro de cada fuente",
        labels={"porcentaje_atipico": "Registros atípicos (%)", a.col_fuente: "Fuente"},
        color="porcentaje_atipico", color_continuous_scale=PALETTES[a.paleta]
    )
    fig_out_pct.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_out_pct.update_layout(template="plotly_white", showlegend=False,
                              yaxis_title="Porcentaje de registros atípicos (%)")

    # El CSV conserva hasta 20 términos por fuente/tipo; el gráfico muestra los 6 principales.
    ngrams = build_ngram_table(outliers, "tokens", a.col_fuente, top_n=20)
    if not ngrams.empty:
        ngrams_plot = (ngrams.sort_values("frecuencia", ascending=False)
                       .groupby(["fuente", "tipo"], group_keys=False).head(6))
        fig_ngrams = px.bar(
            ngrams_plot, x="frecuencia", y="ngrama", color="tipo",
            facet_col="fuente", facet_col_wrap=2, orientation="h",
            title="N-gramas más frecuentes en registros atípicos (por fuente)",
            color_discrete_map={"Unigrama": "#56B4E9", "Bigrama": "#D55E00",
                                "Trigrama": "#E6C84F"},
            labels={"frecuencia": "Frecuencia", "ngrama": "Expresión"}
        )
        fig_ngrams.update_xaxes(matches=None, title_text="Frecuencia")
        fig_ngrams.update_yaxes(categoryorder="total ascending", automargin=True)
        fig_ngrams.update_layout(template="plotly_white", height=1050,
                                 margin={"l": 150, "r": 30, "t": 90, "b": 60})
    else:
        fig_ngrams = make_empty_figure(
            "N-gramas de outliers", "No hay suficientes tokens para calcular n-gramas."
        )

    # 2. Sentimiento: proporciones dentro de cada fuente, usando no atípicos.
    sent = (normal.groupby([a.col_fuente, "sentimiento"]).size()
            .rename("registros").reset_index())
    sent["porcentaje"] = sent.groupby(a.col_fuente)["registros"].transform(
        lambda x: 100 * x / max(x.sum(), 1)
    )
    fig_sent = px.bar(
        sent, x=a.col_fuente, y="porcentaje", color="sentimiento",
        barmode="stack", text=sent["porcentaje"].round(1),
        title="Composición porcentual del sentimiento por fuente (sin outliers)",
        color_discrete_map={"positivo": "#2A9D8F", "neutral": "#A8A8A8",
                            "negativo": "#E76F51"}
    )
    fig_sent.update_layout(template="plotly_white", yaxis_title="Porcentaje (%)",
                           legend_title="Sentimiento")

    # 3. Tópicos: NMF asignado a la percepción, separado por sentimiento.
    topic_data = normal[
        (normal["universo"] == "Imagen percibida") &
        (normal["topico_modelado"].notna())
    ].copy()
    if not topic_data.empty:
        # Completa los valores vacíos con el sentimiento del corpus.
        # Series.replace no admite una Serie como valor de reemplazo.
        topic_data["sentimiento_topico"] = topic_data["sentimiento_topico"].where(
            topic_data["sentimiento_topico"].ne(""),
            topic_data["sentimiento"]
        )
        topic_counts = (topic_data.groupby(
            ["sentimiento_topico", "etiqueta_topico"]
        ).size().rename("registros").reset_index())
        fig_topics = px.bar(
            topic_counts, x="registros", y="etiqueta_topico",
            color="sentimiento_topico", facet_col="sentimiento_topico",
            orientation="h", title="Tópicos emergentes de la imagen percibida",
            labels={"etiqueta_topico": "Interpretación del tópico",
                    "sentimiento_topico": "Sentimiento"},
            color_discrete_map={"positivo": "#2A9D8F", "negativo": "#E76F51"}
        )
        fig_topics.update_layout(template="plotly_white", height=650,
                                 showlegend=False)
    else:
        fig_topics = make_empty_figure(
            "Tópicos emergentes",
            "No se pudieron unir asignaciones de tópicos. Revisa los CSV y los IDs."
        )

    # 4. Scatter exploratorio: muestra reproducible y texto en hover.
    sample = (df.copy() if a.max_puntos <= 0 else
              df.sample(min(a.max_puntos, len(df)), random_state=42).copy())
    # Coordenadas reproducibles de visualización basadas en dos componentes TF-IDF.
    try:
        vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2),
                              min_df=2, strip_accents="unicode")
        X = vec.fit_transform(sample[a.col_texto])
        from sklearn.decomposition import TruncatedSVD
        if min(X.shape) >= 3:
            xy = TruncatedSVD(n_components=2, random_state=42).fit_transform(X)
            sample["eje_1"], sample["eje_2"] = xy[:, 0], xy[:, 1]
        else:
            sample["eje_1"] = np.arange(len(sample))
            sample["eje_2"] = 0
    except Exception:
        sample["eje_1"] = np.arange(len(sample))
        sample["eje_2"] = 0
    # Color codifica el tópico y la forma distingue DMO de percepción,
    # como solicita la rúbrica. El sentimiento permanece disponible en el hover.
    topic_categories = sorted(sample["etiqueta_topico"].fillna("Sin tópico asignado").astype(str).unique())
    topic_colors = px.colors.sample_colorscale(
        PALETTES[a.paleta],
        [0.5] if len(topic_categories) == 1
        else np.linspace(0, 1, len(topic_categories)).tolist()
    )
    topic_color_map = dict(zip(topic_categories, topic_colors))
    fig_sc = px.scatter(
        sample, x="eje_1", y="eje_2", color="etiqueta_topico",
        symbol="universo", hover_name=a.col_fuente,
        hover_data={"id_registro": True, "sentimiento": True,
                    "etiqueta_topico": True, a.col_texto: True,
                    "universo": True, "eje_1": False, "eje_2": False},
        title=f"Mapa exploratorio: color = tópico; forma = DMO/percepción ({len(sample):,} registros)",
        opacity=.68, color_discrete_map=topic_color_map,
        labels={"etiqueta_topico": "Tema", "universo": "Imagen"}
    )
    fig_sc.update_layout(template="plotly_white",
                         xaxis_title="Componente de representación 1",
                         yaxis_title="Componente de representación 2")

    # 5. Semántica global DMO-percepción y análisis de precio/valor/costo.
    texts = df[a.col_texto].tolist()
    cache_file = Path(a.salida).with_name("cache_embeddings_corpus.npz")
    scores, embeddings, semantic_note = semantic_scores(
        texts, a.modelo_semantico, cache_path=cache_file
    )
    if scores is not None:
        df["similitud_precio_valor_costo"] = scores
        similarity_label = "Similitud semántica coseno"
        method_label = semantic_note
        dmo_mask = df["universo"].eq("Imagen proyectada (DMO)").to_numpy()
        per_mask = df["universo"].eq("Imagen percibida").to_numpy()
        dmo_centroid = embeddings[dmo_mask].mean(axis=0)
        per_centroid = embeddings[per_mask].mean(axis=0)
        dmo_centroid = dmo_centroid / max(np.linalg.norm(dmo_centroid), 1e-12)
        per_centroid = per_centroid / max(np.linalg.norm(per_centroid), 1e-12)
        global_alignment = float(np.dot(dmo_centroid, per_centroid))
        dmo_reference = np.dot(embeddings, dmo_centroid)
        df["similitud_con_centroide_DMO"] = dmo_reference
        alignment_note = (
            "Índice exploratorio: coseno entre los centroides de embeddings "
            "de SECTUR y percepción; no equivale a porcentaje de coincidencia."
        )
    else:
        try:
            vec_price = TfidfVectorizer(ngram_range=(1, 2), max_features=30000,
                                        strip_accents="unicode")
            matrix = vec_price.fit_transform(texts + [CONCEPTO_PRECIO])
            sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        except ValueError:
            sims = np.zeros(len(df))
        df["similitud_precio_valor_costo"] = sims
        similarity_label = "Proximidad léxica TF-IDF (provisional)"
        method_label = semantic_note
        global_alignment = np.nan
        df["similitud_con_centroide_DMO"] = np.nan
        alignment_note = "No disponible: se requiere el modelo semántico local."

    # Indicador léxico explícito, separado de la similitud contextual.
    concept_pattern = (
        r"\b(precio|precios|valor|costo|costos|caro|cara|caros|caras|"
        r"barato|barata|baratos|baratas|económico|económica|tarifa|tarifas|"
        r"entrada|boleto|boletos|presupuesto|gasto|vale la pena)\b"
    )
    df["mencion_explicita_precio"] = (
        df[a.col_texto].str.lower().str.contains(concept_pattern, regex=True, na=False)
    )
    df["similitud_precio_valor_costo"] = pd.to_numeric(
        df["similitud_precio_valor_costo"], errors="coerce"
    )

    # Resumen por universo y fuente: frecuencia explícita, similitud y sentimiento.
    price_summary = (df.groupby(["universo", a.col_fuente], dropna=False)
        .agg(registros=("id_registro", "size"),
             menciones_explicitas=("mencion_explicita_precio", "sum"),
             similitud_media=("similitud_precio_valor_costo", "mean"),
             similitud_mediana=("similitud_precio_valor_costo", "median"))
        .reset_index())
    price_summary["menciones_explicitas_pct"] = (
        100 * price_summary["menciones_explicitas"] /
        price_summary["registros"].clip(lower=1)
    )
    sent_price = (df.pivot_table(
        index=["universo", a.col_fuente], columns="sentimiento",
        values="id_registro", aggfunc="count", fill_value=0
    ).reset_index())
    for sentiment_name in ("positivo", "neutral", "negativo"):
        if sentiment_name not in sent_price.columns:
            sent_price[sentiment_name] = 0
        sent_price[f"{sentiment_name}_pct"] = (
            100 * sent_price[sentiment_name] /
            sent_price[["positivo", "neutral", "negativo"]].sum(axis=1).clip(lower=1)
        )
    price_summary = price_summary.merge(
        sent_price[["universo", a.col_fuente, "positivo_pct", "neutral_pct", "negativo_pct"]],
        on=["universo", a.col_fuente], how="left"
    )
    fig_price_summary = px.bar(
        price_summary, x=a.col_fuente, y="similitud_media", color="universo",
        barmode="group", hover_data=["registros", "menciones_explicitas_pct",
                                     "positivo_pct", "neutral_pct", "negativo_pct"],
        title="Precio/valor/costo: similitud semántica media por fuente",
        labels={"similitud_media": "Similitud media", a.col_fuente: "Fuente",
                "universo": "Universo"},
        color_discrete_map={"Imagen proyectada (DMO)": "#457B9D",
                            "Imagen percibida": "#E07A5F"}
    )
    fig_price_summary.update_layout(template="plotly_white")

    # Exploración de todos los registros por defecto; --max-puntos limita solo si se solicita.
    price_sample = df.copy()
    fig_price = px.scatter(
        price_sample, x="similitud_precio_valor_costo",
        y="polaridad" if price_sample["polaridad"].notna().any()
        else "similitud_precio_valor_costo",
        color="universo", symbol="sentimiento",
        hover_data=[a.col_fuente, a.col_texto, "sentimiento", "id_registro"],
        title="Todos los registros: relación semántica con precio / valor / costo",
        color_discrete_map={"Imagen proyectada (DMO)": "#457B9D",
                            "Imagen percibida": "#E07A5F"}
    )
    fig_price.update_layout(template="plotly_white",
        xaxis_title=similarity_label,
        yaxis_title="Polaridad textual" if df["polaridad"].notna().any()
        else "Similitud semántica")

    top = df.nlargest(5, "similitud_precio_valor_costo").copy()
    top_show = top[[a.col_fuente, "universo", "sentimiento",
                    "similitud_precio_valor_costo", a.col_texto]].copy()
    top_show["similitud_precio_valor_costo"] = (
        top_show["similitud_precio_valor_costo"].round(4)
    )
    fig_table = go.Figure(data=[go.Table(
        header=dict(values=["Fuente", "Universo", "Sentimiento", "Similitud", "Comentario"],
                    fill_color="#243447", font_color="white", align="left"),
        cells=dict(values=[top_show[c].astype(str).tolist() for c in top_show.columns],
                   align="left", height=58)
    )])
    fig_table.update_layout(title="Cinco comentarios más próximos al concepto")

    # Indicador global DMO-percepción.
    if np.isfinite(global_alignment):
        fig_alignment = go.Figure(go.Indicator(
            mode="number+gauge", value=global_alignment,
            number={"valueformat": ".3f"},
            title={"text": "Similitud semántica global entre DMO y percepción"},
            gauge={"axis": {"range": [-1, 1]}, "bar": {"color": "#457B9D"},
                   "steps": [{"range": [-1, 0], "color": "#FCE8E6"},
                             {"range": [0, 1], "color": "#E6F2F5"}]}
        ))
        fig_alignment.update_layout(template="plotly_white", height=300)
    else:
        fig_alignment = make_empty_figure(
            "Similitud semántica global DMO-percepción",
            "No disponible: ejecuta con --modelo-semantico y un modelo local."
        )

    # Comparación por fuente respecto al centroide institucional.
    if scores is not None:
        alignment_source = (df.groupby(["universo", a.col_fuente])
            ["similitud_con_centroide_DMO"].mean().reset_index())
        fig_alignment_source = px.bar(
            alignment_source, x=a.col_fuente, y="similitud_con_centroide_DMO",
            color="universo", title="Similitud media de cada fuente con el centroide DMO",
            labels={"similitud_con_centroide_DMO": "Coseno con centroide DMO",
                    a.col_fuente: "Fuente", "universo": "Universo"},
            color_discrete_map={"Imagen proyectada (DMO)": "#457B9D",
                                "Imagen percibida": "#E07A5F"}
        )
        fig_alignment_source.update_layout(template="plotly_white")
    else:
        alignment_source = pd.DataFrame()
        fig_alignment_source = make_empty_figure(
            "Similitud por fuente", "Requiere embeddings semánticos locales."
        )

    # 6. Resumen de tópicos por fuente, para trazabilidad.
    if not topic_data.empty:
        source_topic = (topic_data.groupby(
            [a.col_fuente, "sentimiento_topico", "etiqueta_topico"]
        ).size().rename("registros").reset_index())
        fig_source_topic = px.bar(
            source_topic, x=a.col_fuente, y="registros",
            color="etiqueta_topico", facet_row="sentimiento_topico",
            title="Distribución de tópicos por fuente de percepción",
            labels={"etiqueta_topico": "Tópico interpretado"}
        )
        fig_source_topic.update_layout(template="plotly_white", height=750)
    else:
        fig_source_topic = make_empty_figure(
            "Tópicos por fuente", "No hay asignaciones disponibles para graficar."
        )

    # HTML seguro para título y textos de configuración.
    title_html = html.escape(a.titulo)
    dmo_html = html.escape(a.dmo)
    lang_html = html.escape(a.idioma)
    palette_html = html.escape(a.paleta)
    plotly_written = False
    def plot_div(fig):
        nonlocal plotly_written
        include = True if not plotly_written else False
        plotly_written = True
        return fig.to_html(full_html=False, include_plotlyjs=include,
                           config={"displaylogo": False, "responsive": True})

    note = (
        "Los tópicos NMF se incorporan desde las asignaciones corregidas y se interpretan "
        "a partir de sus palabras representativas; no son categorías predefinidas. "
        "Los registros atípicos se conservan y se analizan por separado. "
        "El mapa de comentarios codifica el tópico mediante color y el universo DMO/percepción mediante forma; el sentimiento aparece en el hover. "
        + method_label + " " + alignment_note
    )
    html_doc = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title_html}</title>
<style>
:root{{--ink:#172536;--muted:#627184;--bg:#f3f6fa;--line:#e5eaf0;}}
*{{box-sizing:border-box}}body{{font-family:Inter,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--ink);margin:0}}
header{{background:linear-gradient(120deg,#132238,#244966);color:white;padding:34px max(5vw,22px)}}
header p{{color:#d7e2ee;margin-bottom:0}}main{{max-width:1400px;margin:24px auto;padding:0 20px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px}}
.card,.panel{{background:white;border:1px solid var(--line);border-radius:15px;padding:18px;margin:14px 0;box-shadow:0 5px 18px #1725360a}}
.num{{font-size:30px;font-weight:750;letter-spacing:-.5px}}small,.muted{{color:var(--muted)}}
.note{{background:#fff8e8;border:1px solid #f1dfb4;border-left:5px solid #d9a441;padding:16px;border-radius:10px;line-height:1.55}}
h2{{font-size:20px;margin:4px 0 12px;color:#18324b}}.sub{{color:var(--muted);font-size:13px}}
footer{{color:var(--muted);font-size:13px;padding:12px 4px 30px}}
@media(max-width:650px){{header{{padding:25px 20px}}main{{padding:0 10px}}.card,.panel{{padding:12px}}}}
</style></head><body>
<header><h1>{title_html}</h1>
<p>Comparación entre imagen institucional (DMO) e imagen percibida en fuentes digitales</p></header>
<main>
<section class="kpis">
<div class="card"><small>Registros analizados</small><div class="num">{n:,}</div></div>
<div class="card"><small>Imagen proyectada · {pct_dmo:.1f}%</small><div class="num">{n_dmo:,}</div></div>
<div class="card"><small>Imagen percibida · {pct_per:.1f}%</small><div class="num">{n_per:,}</div></div>
<div class="card"><small>Registros atípicos</small><div class="num">{len(outliers):,}</div></div>
</section>
<div class="note"><b>Nota metodológica.</b> {html.escape(note)}</div>
<section class="panel"><h2>1. Detección y análisis de valores atípicos</h2>
<p class="sub">Los n-gramas se calcularon a partir de la columna tokens de los registros marcados como atípicos.</p>
{plot_div(fig_out)}{plot_div(fig_out_pct)}{plot_div(fig_ngrams)}</section>
<section class="panel"><h2>2. Sentimiento por fuente</h2>
<p class="sub">Porcentajes calculados dentro de cada fuente; se excluyen outliers de esta vista.</p>
{plot_div(fig_sent)}</section>
<section class="panel"><h2>3. Tópicos emergentes de la percepción</h2>
<p class="sub">Tópicos positivos y negativos aprendidos automáticamente del corpus; las etiquetas numéricas se interpretan mediante sus palabras representativas.</p>
{plot_div(fig_topics)}{plot_div(fig_source_topic)}</section>
<section class="panel"><h2>4. Explorador de comentarios</h2>
<p class="sub">Cada punto representa un registro. El color identifica el tópico y la forma distingue imagen proyectada (DMO) de imagen percibida. Al pasar el cursor se muestran fuente, sentimiento, tópico y comentario. Los registros DMO se identifican como contenido institucional sin NMF.</p>
{plot_div(fig_sc)}</section>
<section class="panel"><h2>5. Comparación semántica DMO vs. percepción</h2>
<p class="sub">{html.escape(alignment_note)}</p>
{plot_div(fig_alignment)}{plot_div(fig_alignment_source)}</section>
<section class="panel"><h2>6. Precio, valor y costo</h2>
<p class="sub">{html.escape(method_label)}. Las menciones explícitas se distinguen de la similitud contextual.</p>
{plot_div(fig_price_summary)}{plot_div(fig_price)}{plot_div(fig_table)}</section>
<footer><b>Configuración:</b> idioma {lang_html} · paleta {palette_html} · fuente institucional {dmo_html}.
<br>Herramienta local y exploratoria. Los resultados dependen del corpus y de la calidad de sus fuentes.
</footer></main></body></html>"""

    output = Path(a.salida)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html_doc, encoding="utf-8")
    # Exporta tablas de resultados para trazabilidad y análisis reproducible.
    summary_path = output.with_name(output.stem + "_resumen_precio_valor_costo.csv")
    price_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    scores_path = output.with_name(output.stem + "_comentarios_similitud.csv")
    export_cols = ["id_registro", a.col_fuente, "universo", "sentimiento",
                   "similitud_precio_valor_costo", "mencion_explicita_precio",
                   "similitud_con_centroide_DMO", a.col_texto]
    df[export_cols].to_csv(scores_path, index=False, encoding="utf-8-sig")
    if not alignment_source.empty:
        alignment_path = output.with_name(output.stem + "_alineacion_por_fuente.csv")
        alignment_source.to_csv(alignment_path, index=False, encoding="utf-8-sig")
    print(f"Resumen precio/valor/costo exportado: {summary_path.resolve()}")
    print(f"Similitudes por comentario exportadas: {scores_path.resolve()}")

    # Exporta los n-gramas calculados para conservar trazabilidad.
    if not ngrams.empty:
        ngrams_path = output.with_name(output.stem + "_ngramas_outliers.csv")
        ngrams.to_csv(ngrams_path, index=False, encoding="utf-8-sig")
        print(f"N-gramas exportados: {ngrams_path.resolve()}")
    print(f"Dashboard generado: {output.resolve()}")
    print(f"Registros: {n:,}; DMO: {n_dmo:,}; percepción: {n_per:,}; outliers: {len(outliers):,}")
    print(f"Asignaciones de tópicos unidas: {int(df['topico_modelado'].notna().sum()):,}")
    print(f"Precio/valor/costo: {method_label}")

if __name__ == "__main__":
    main()
