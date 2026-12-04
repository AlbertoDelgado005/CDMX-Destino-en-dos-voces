#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Procesamiento autónomo para CDMX: Destino en dos voces.

Integra la metodología de los scripts originales:
- Limpieza conservadora y tokenización del 03_preprocesamiento.py
- TF-IDF + SVD + IsolationForest (300 estimadores, contaminación 0.05)
  del 04_deteccion_outliers.py
- CardiffNLP twitter-xlm-roberta-base-sentiment del
  20_clasificacion_sentimientos.py
- NMF con cinco tópicos por polaridad para percepción.

Este script NO genera el dashboard: produce los CSV que alimentarán main_v3.
"""

from __future__ import annotations
import argparse
import re
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore", category=UserWarning)

STOPWORDS = set("""
a al algo algunas algunos ante antes como con contra cual cuando de del desde
donde durante e el ella ellas ellos en entre era erais eran eras eres es esa
esas ese eso esos esta estaba estaban estado estamos estan estar estas este
esto estos fue fueron ha habeis habia han hasta hay la las le les lo los mas
me mi mis mucha muchas mucho muchos muy nada ni no nos nosotros nuestra
nuestras nuestro nuestros o os otra otras otro otros para pero poco por porque
que quien quienes se sea sean ser si sido sin sobre sois son su sus te teneis
tenia tienen toda todas todo todos tu tus un una unas uno unos y ya
the a an and are as at be been being by for from had has have he her hers him
his i in is it its me my of on or our ours she that the their theirs them
there these they this those to was we were what when where which who will with
you your yours
""".split())


def limpiar_texto(texto):
    if pd.isna(texto):
        return ""
    texto = unicodedata.normalize("NFKC", str(texto)).lower()
    texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)
    texto = re.sub(r"[\r\n\t]+", " ", texto)
    texto = re.sub(r"(?<!\w)[#@]", "", texto)
    texto = re.sub(r"[^\wáéíóúüñ\s]", " ", texto, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", texto).strip()


STOPWORDS_IDIOMA = {
    "es": STOPWORDS,
    "en": set("a an the and or but if then with of to in on at for from by is are was were be been being this that these those it its as".split()),
    "fr": set("a au aux avec ce ces dans de des du elle en et eux il je la le les leur lui ma mais me même mes moi mon ne nos notre nous on ou par pas pour que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous".split()),
}

def tokenizar(texto, idioma="es"):
    tokens = re.findall(r"[a-záéíóúüñàâçèéêëîïôûùüÿœ]+(?:'[a-z]+)?", texto, flags=re.IGNORECASE)
    stop = STOPWORDS_IDIOMA.get(idioma.lower().split("-")[0], STOPWORDS_IDIOMA["es"])
    return " ".join(t for t in tokens if len(t) > 1 and t not in stop)


def bool_col(s):
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "si", "sí", "yes"])


def detectar_outliers(df, outdir, contamination=0.05):
    frames, summaries, ngrams = [], [], []
    for source, group0 in df.groupby("fuente", dropna=False):
        group = group0.copy()
        group = group[group["tokens"].str.strip().ne("")].copy()
        n = len(group)
        if n < 10:
            group["es_outlier"] = False
            group["puntuacion_anomalia"] = np.nan
            frames.append(group)
            continue
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_df=0.98,
            max_features=5000, sublinear_tf=True
        )
        try:
            X = vectorizer.fit_transform(group["tokens"])
        except ValueError:
            group["es_outlier"] = False
            group["puntuacion_anomalia"] = np.nan
            frames.append(group)
            continue
        if min(X.shape) < 3:
            group["es_outlier"] = False
            group["puntuacion_anomalia"] = np.nan
            frames.append(group)
            continue
        components = min(50, X.shape[0] - 1, X.shape[1] - 1)
        svd = TruncatedSVD(n_components=components, random_state=42)
        reduced = svd.fit_transform(X)
        model = IsolationForest(
            n_estimators=300, contamination=contamination,
            random_state=42, n_jobs=-1
        )
        pred = model.fit_predict(reduced)
        scores = model.decision_function(reduced)
        group["es_outlier"] = pred == -1
        group["puntuacion_anomalia"] = -scores
        group["componentes_svd"] = components
        group["varianza_svd_explicada"] = float(svd.explained_variance_ratio_.sum())
        summaries.append({
            "fuente": source, "textos_analizados": n,
            "outliers_detectados": int(group["es_outlier"].sum()),
            "porcentaje_outliers": round(100 * group["es_outlier"].mean(), 2),
            "variables_tfidf": X.shape[1], "componentes_svd": components,
            "varianza_svd_explicada": float(svd.explained_variance_ratio_.sum())
        })
        out = group[group["es_outlier"]]
        for ngram in (1, 2, 3):
            docs = out["tokens"].tolist()
            if not docs:
                continue
            try:
                cv = CountVectorizer(ngram_range=(ngram, ngram), min_df=1,
                                     token_pattern=r"(?u)\b[a-záéíóúüñ]{2,}\b")
                mat = cv.fit_transform(docs)
                counts = np.asarray(mat.sum(axis=0)).ravel()
                terms = cv.get_feature_names_out()
                for idx in np.argsort(counts)[::-1][:25]:
                    if counts[idx]:
                        ngrams.append({"fuente": source, "tipo": ngram,
                                       "ngrama": terms[idx], "frecuencia": int(counts[idx])})
            except ValueError:
                pass
        frames.append(group)
    result = pd.concat(frames).sort_index() if frames else df.copy()
    # Conserva también registros vacíos/cortos que no entraron al ajuste.
    missing_ids = set(df["id_registro"]) - set(result["id_registro"])
    if missing_ids:
        extra = df[df["id_registro"].isin(missing_ids)].copy()
        extra["es_outlier"] = False
        extra["puntuacion_anomalia"] = np.nan
        result = pd.concat([result, extra], ignore_index=True)
    pd.DataFrame(summaries).to_csv(outdir / "resumen_outliers.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ngrams).to_csv(outdir / "ngramas_outliers.csv", index=False, encoding="utf-8-sig")
    return result


def clasificar_sentimiento(df, model_name, batch_size=16, max_length=256):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    print(f"Cargando modelo de sentimiento: {model_name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()
    label_map = {}
    for idx, name in model.config.id2label.items():
        low = str(name).lower()
        if "neg" in low: label_map[int(idx)] = "negativo"
        elif "neu" in low: label_map[int(idx)] = "neutral"
        elif "pos" in low: label_map[int(idx)] = "positivo"
        else: raise ValueError(f"Etiqueta no reconocida: {name}")
    texts = df["texto_original"].fillna("").astype(str).tolist()
    n = len(texts)
    neg = np.zeros(n); neu = np.zeros(n); pos = np.zeros(n)
    labels = ["sin_texto"] * n
    valid = [i for i, t in enumerate(texts) if t.strip()]
    for start in range(0, len(valid), batch_size):
        ids = valid[start:start + batch_size]
        batch = [texts[i] for i in ids]
        inputs = tokenizer(batch, padding=True, truncation=True,
                           max_length=max_length, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=1).cpu().numpy()
        for j, original_idx in enumerate(ids):
            named = {label_map[k]: float(probs[j, k]) for k in range(len(probs[j]))}
            neg[original_idx] = named["negativo"]
            neu[original_idx] = named["neutral"]
            pos[original_idx] = named["positivo"]
            labels[original_idx] = max(named, key=named.get)
        print(f"Sentimiento: {min(start + len(ids), len(valid)):,}/{len(valid):,}")
    df["score_negativo"], df["score_neutral"], df["score_positivo"] = neg, neu, pos
    df["sentimiento"] = labels
    df["polaridad"] = pos - neg
    df["confianza_sentimiento"] = np.maximum.reduce([neg, neu, pos])
    return df


def entrenar_nmfs(df, outdir, dmo_label, n_topics=5):
    """NMF por sentimiento, exclusivamente sobre percepción y no outliers."""
    perception = df[
        df["fuente"].str.casefold().ne(dmo_label.casefold()) &
        ~df["es_outlier"] &
        df["sentimiento"].isin(["positivo", "negativo"])
    ].copy()
    assignments = []
    topic_words = []
    fallback_rows = []
    representative_rows = []
    for sentiment in ("positivo", "negativo"):
        part = perception[perception["sentimiento"] == sentiment].copy()
        if len(part) < max(20, n_topics * 5):
            print(f"Grupo {sentiment} pequeño ({len(part)}): se usa frecuencia de palabras.")
            try:
                cv_small = CountVectorizer(ngram_range=(1, 2), min_df=1, max_features=100)
                mat_small = cv_small.fit_transform(part["tokens"].fillna(""))
                sums = np.asarray(mat_small.sum(axis=0)).ravel()
                terms_small = cv_small.get_feature_names_out()
                for ix in np.argsort(sums)[::-1][:30]:
                    if sums[ix] > 0:
                        fallback_rows.append({"sentimiento": sentiment, "termino": terms_small[ix],
                                              "frecuencia": int(sums[ix]), "metodo": "Frecuencia (grupo pequeño)"})
            except ValueError:
                pass
            continue
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_df=0.95,
            max_features=20000, strip_accents="unicode"
        )
        try:
            X = vectorizer.fit_transform(part["tokens"].fillna(""))
        except ValueError:
            continue
        k = min(n_topics, X.shape[0] - 1, X.shape[1] - 1)
        if k < 2:
            continue
        nmf = NMF(n_components=k, random_state=42, max_iter=500,
                  init="nndsvda")
        W = nmf.fit_transform(X)
        H = nmf.components_
        terms = vectorizer.get_feature_names_out()
        part["topico_dominante"] = W.argmax(axis=1) + 1
        part["peso_topico_dominante"] = W.max(axis=1)
        part["sentimiento_topico"] = sentiment
        assignments.append(part[["id_registro", "topico_dominante",
                                 "peso_topico_dominante", "sentimiento_topico"]])
        for topic_idx, weights in enumerate(H, start=1):
            top_idx = np.argsort(weights)[::-1][:15]
            topic_words.append({
                "sentimiento": sentiment,
                "topico": topic_idx,
                "palabras_representativas": ", ".join(terms[top_idx]),
                "pesos_palabras": ", ".join(f"{weights[i]:.5f}" for i in top_idx)
            })
            top_positions = np.argsort(W[:, topic_idx - 1])[::-1][:3]
            for rank, pos in enumerate(top_positions, start=1):
                representative_rows.append({
                    "sentimiento": sentiment, "topico": topic_idx, "rango": rank,
                    "id_registro": part.iloc[pos]["id_registro"],
                    "fuente": part.iloc[pos]["fuente"],
                    "comentario_representativo": part.iloc[pos]["texto_original"],
                    "peso_topico": float(W[pos, topic_idx - 1])
                })
    assign_df = (pd.concat(assignments, ignore_index=True) if assignments else
                 pd.DataFrame(columns=["id_registro", "topico_dominante",
                                       "peso_topico_dominante", "sentimiento_topico"]))
    words_df = pd.DataFrame(topic_words)
    assign_df.to_csv(outdir / "asignacion_topicos_autonomos.csv", index=False, encoding="utf-8-sig")
    words_df.to_csv(outdir / "palabras_topicos_autonomos.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fallback_rows).to_csv(outdir / "frecuencias_fallback.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(representative_rows).to_csv(outdir / "comentarios_representativos_autonomos.csv", index=False, encoding="utf-8-sig")
    if not assign_df.empty:
        df = df.merge(assign_df[["id_registro", "topico_dominante",
                                 "peso_topico_dominante", "sentimiento_topico"]],
                      on="id_registro", how="left", suffixes=("", "_nmf"))
    return df, assign_df, words_df


def main():
    p = argparse.ArgumentParser(description="Pipeline autónomo DMO vs percepción.")
    p.add_argument("--csv", required=True)
    p.add_argument("--col-texto", required=True)
    p.add_argument("--col-fuente", required=True)
    p.add_argument("--dmo", required=True)
    p.add_argument("--idioma", default="es", help="Idioma principal: es, en o fr.")
    p.add_argument("--salida", default="resultados_autonomos")
    p.add_argument("--modelo-sentimiento", default="cardiffnlp/twitter-xlm-roberta-base-sentiment")
    p.add_argument("--sin-sentimiento", action="store_true",
                   help="Omitir inferencia de sentimiento para pruebas rápidas.")
    p.add_argument("--contaminacion", type=float, default=0.05)
    p.add_argument("--topicos", type=int, default=5)
    a = p.parse_args()
    outdir = Path(a.salida)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(a.csv)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)
    for col in (a.col_texto, a.col_fuente):
        if col not in df.columns:
            raise ValueError(f"No existe la columna requerida: {col}")
    df = df.copy()
    df["texto_original"] = df[a.col_texto].fillna("").astype(str)
    df["fuente"] = df[a.col_fuente].fillna("").astype(str)
    df = df[df["texto_original"].str.strip().ne("") & df["fuente"].str.strip().ne("")].copy()
    if "id_registro" not in df:
        df["id_registro"] = [f"registro_{i}" for i in range(len(df))]
    else:
        df["id_registro"] = df["id_registro"].astype(str)
    df["texto_limpio"] = df["texto_original"].map(limpiar_texto)
    df["tokens"] = df["texto_limpio"].map(lambda x: tokenizar(x, a.idioma))
    df["longitud_original"] = df["texto_original"].str.len()
    df["numero_tokens"] = df["tokens"].map(lambda x: len(x.split()) if x else 0)
    df["texto_vacio"] = df["texto_limpio"].eq("")
    df["texto_corto"] = df["numero_tokens"] < 3
    df["duplicado_texto_normalizado"] = df.duplicated(["fuente", "texto_limpio"], keep=False)
    print(f"Corpus cargado y limpiado: {len(df):,} registros; fuentes: {df['fuente'].nunique()}")
    df = detectar_outliers(df, outdir, a.contaminacion)
    if a.sin_sentimiento:
        df["sentimiento"] = "no_calculado"
        df["polaridad"] = np.nan
        df["score_negativo"] = df["score_neutral"] = df["score_positivo"] = np.nan
        df["confianza_sentimiento"] = np.nan
    else:
        df = clasificar_sentimiento(df, a.modelo_sentimiento)
    df, topic_assign, topic_words = entrenar_nmfs(df, outdir, a.dmo, a.topicos)
    corpus_path = outdir / "corpus_procesado_autonomo.csv"
    df.to_csv(corpus_path, index=False, encoding="utf-8-sig")
    summary = df.groupby(["fuente", "sentimiento"], dropna=False).size().rename("registros").reset_index()
    summary.to_csv(outdir / "resumen_sentimientos.csv", index=False, encoding="utf-8-sig")
    print("\nPIPELINE AUTÓNOMO TERMINADO")
    print("Corpus:", corpus_path.resolve())
    print("Outliers:", int(df["es_outlier"].sum()))
    print("Asignaciones NMF:", len(topic_assign))
    print("Palabras de tópicos:", len(topic_words))
    print("Salida:", outdir.resolve())


if __name__ == "__main__":
    main()
