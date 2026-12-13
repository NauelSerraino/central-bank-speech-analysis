"""
BERTopic seed stability (Reviewer #1, R2 point 2).

Re-fits BERTopic under the same seeds used for TWEC, changing only the UMAP
random_state (HDBSCAN and c-TF-IDF are deterministic, document embeddings are
cached). Labels are assigned as in 05_final_output.py with tau* fixed at the
production value, so differences come from the seed only.

Output: data/06_robustness/bertopic_seed_summary.csv (Table A2 in the paper),
mean / median over the 10 seed pairs of
  - yearly category shares       Pearson r of the region x year x category shares
  - prevalence ranking, Fed/ECB  Spearman rho of the categories ranked by share
The ECB-Fed divergence ranking cited in the text is logged only.

Seed 1 is the production configuration and reproduces data/01_bertopic.
"""

import os
import json
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from umap import UMAP
from sentence_transformers import util
from sklearn.metrics.pairwise import cosine_distances

from develop.utils.paths import DATA
from develop.utils.logger import LoggerManager
from develop.core.vectors_flags.label_assinger import LabelAssigner

log_mgr = LoggerManager(name="bertopic_seed", log_file="06b_bertopic_seed_stability.log", clear_log=True)
logger  = log_mgr.get_logger()

# ── paths ──────────────────────────────────────────────────────────────────────
OUT_DIR   = os.path.join(DATA, "06_robustness")
BERTOPIC  = os.path.join(DATA, "01_bertopic")
METRICS   = os.path.join(DATA, "04_create_metrics")
CORPUS    = os.path.join(DATA, "00_preprocessed_corpus")
GRID_CFG  = os.path.join(DATA, "bertopic_grid", "best_config.json")
os.makedirs(OUT_DIR, exist_ok=True)

# ── constants ──────────────────────────────────────────────────────────────────
SEEDS     = [1, 42, 456, 789, 1000]
TAU       = 0.30                      # production tau*
CORE      = ["Financial Markets", "Interest Rates", "Industries"]   # topics cited in the text
BASE_SEED = 1
YEARS     = (2000, 2025)
REGION_MAP = {"USA": "Fed", "EU": "ECB"}
SYNTHETIC = {
    "monetary policy and interest rates":        "Interest Rates",
    "inflation and consumer prices":             "Inflation",
    "labor market and employment":               "Employment",
    "financial markets and banking":             "Financial Markets",
    "fiscal policy and government spending":     "Fiscal Policy",
    "international trade and global economy":    "International Trade",
    "economic development and inequality":       "Inequality",
    "climate change and sustainable finance":    "Climate Change",
    "industrial and sectoral economics":         "Industries",
    "behavioral economics and expectations":     "Behavioral Economics",
    "policy communication and forward guidance": "Forward Guidance",
}


# ── BERTopic fit (same settings as 01b_bertopic.py, seed varies) ──────────────

def load_documents(folder_path, paragraphs_per_doc):
    """Same document construction as 01b_bertopic.load_documents (copied: importing
    01b would reset its log)."""
    docs, years, regions = [], [], []
    for file in sorted(Path(folder_path).glob("*.txt")):
        parts = file.stem.split("_")
        with open(file, "r", encoding="utf-8") as f:
            paragraphs = [p.strip() for p in f.read().split("\n\n") if p.strip()]
        for i in range(0, len(paragraphs), paragraphs_per_doc):
            grouped = " ".join(paragraphs[i:i + paragraphs_per_doc])
            if grouped.strip():
                docs.append(grouped)
                years.append(int(parts[0]))
                regions.append(parts[1].upper())
    return pd.DataFrame({"doc": docs, "year": years, "region": regions})


def fit_seed(docs, embeddings, cfg, seed):
    """Fit BERTopic with UMAP random_state=seed; return doc topics and topic words."""
    umap_model = UMAP(n_neighbors=cfg["n_neighbors"], n_components=5, min_dist=0.0,
                      metric="cosine", low_memory=False, random_state=seed)
    hdbscan_model = HDBSCAN(min_cluster_size=cfg["min_cluster_size"], metric="euclidean",
                            cluster_selection_method="eom", prediction_data=True)
    model = BERTopic(umap_model=umap_model, hdbscan_model=hdbscan_model,
                     top_n_words=10, language="english", calculate_probabilities=False)
    topics, _ = model.fit_transform(docs, embeddings=embeddings)
    words = pd.DataFrame([
        {"topic": t, "word": w, "prob": p}
        for t in model.get_topic_info()["Topic"] if t != -1
        for w, p in model.get_topic(t)
    ])
    return np.asarray(topics), words


# ── labeling (same as 05_final_output.py) ─────────────────────────────────────

def label_documents(df_docs, topics, words, tau=TAU):
    """Per-document category ('noise' / 'unlabeled' / short label) and {category: words}.
    Same rule as LabelAssigner.assign_labels (first label with similarity > tau), tau fixed."""
    topic_to_words = words.groupby("topic")["word"].apply(list).to_dict()
    topic_df = pd.DataFrame({"topic": sorted(topic_to_words)})
    topic_df["word"] = topic_df["topic"].map(topic_to_words)

    assigner = LabelAssigner.get_instance()
    strings = topic_df["word"].astype(str).apply(assigner._clean_word)
    sims = util.cos_sim(assigner.label_embs,
                        assigner.model.encode(list(strings), convert_to_numpy=True)).numpy()
    topic_df["label"] = [next((assigner.labels[j] for j in range(len(assigner.labels))
                               if sims[j, i] > tau), None) for i in range(sims.shape[1])]
    topic_to_label = topic_df.set_index("topic")["label"].map(SYNTHETIC).to_dict()

    cat = pd.Series(topics).map(topic_to_label).fillna("unlabeled")
    cat[topics == -1] = "noise"
    out = df_docs[["year", "region"]].copy()
    out["topic"]    = topics
    out["category"] = cat.values

    label_to_words = (topic_df.assign(short_topic=topic_df["label"].map(SYNTHETIC))
                              .dropna(subset=["short_topic"])
                              .explode("word")
                              .groupby("short_topic")["word"]
                              .apply(lambda x: set(x.dropna()))
                              .to_dict())
    return out, label_to_words


# ── divergence (same as 05_final_output.py) ───────────────────────────────────

def load_twec():
    emb = pd.read_parquet(os.path.join(METRICS, "df_2000-2025.parquet"))
    emb = emb[["word", "embedding", "region", "year", "count", "norm"]].copy()
    emb["region"] = emb["region"].map(REGION_MAP)
    emb["embedding"] = emb["embedding"].apply(np.asarray)
    return emb


def divergence_ranking(emb, label_to_words):
    # a word shared by several categories enters each of their centroids, as in 05
    df = emb.copy()
    df["importance"] = df["count"] * df["norm"]

    centroids = {}
    for topic, words in label_to_words.items():
        df_t = df[df["word"].isin(words)]
        for (region, year), g in df_t.groupby(["region", "year"]):
            w = g["importance"].values
            centroids[(region, topic, year)] = (np.stack(g["embedding"].values) * w[:, None]).sum(0) / w.sum()

    records = []
    for (region, topic, year), ecb in centroids.items():
        if region != "ECB" or ("Fed", topic, year) not in centroids:
            continue
        fed = centroids[("Fed", topic, year)]
        records.append({"topic": topic, "year": year,
                        "distance": cosine_distances(ecb[None], fed[None])[0, 0]})
    return pd.DataFrame(records).groupby("topic")["distance"].mean().sort_values(ascending=False)


# ── comparison helpers ─────────────────────────────────────────────────────────

def prevalence(labeled):
    """Category shares over labeled docs, per region (overall) and per region-year."""
    lab = labeled[~labeled["category"].isin(["noise", "unlabeled"])]
    overall = (lab.groupby(["region", "category"]).size()
                  .groupby(level=0).transform(lambda s: s / s.sum()))
    yearly = (lab.groupby(["region", "year", "category"]).size()
                 .groupby(level=[0, 1]).transform(lambda s: s / s.sum()))
    return overall, yearly


def pairwise(values, fn):
    """Symmetric seed x seed matrix of fn(values[a], values[b])."""
    m = pd.DataFrame(index=SEEDS, columns=SEEDS, dtype=float)
    for a, b in itertools.product(SEEDS, SEEDS):
        m.loc[a, b] = fn(values[a], values[b])
    m.index   = [f"seed={s}" for s in SEEDS]
    m.columns = [f"seed={s}" for s in SEEDS]
    return m


def spearman(a, b):
    idx = a.index.union(b.index)
    return a.reindex(idx).rank().corr(b.reindex(idx).rank(), method="pearson")


def pearson_aligned(a, b):
    idx = a.index.union(b.index)
    return a.reindex(idx, fill_value=0).corr(b.reindex(idx, fill_value=0))


def offdiag(m):
    v = m.values.astype(float)
    return v[~np.eye(len(v), dtype=bool)]


def mean_median(m):
    return pd.Series({"mean": offdiag(m).mean(), "median": np.median(offdiag(m))})


# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    with open(GRID_CFG) as f:
        cfg = json.load(f)
    logger.info(f"Production config: {cfg} | seeds: {SEEDS}")

    df_docs = load_documents(CORPUS, cfg["paragraphs_per_doc"])
    emb_path = os.path.join(BERTOPIC, f"doc_embeddings_p{cfg['paragraphs_per_doc']}.npy")
    embeddings = np.load(emb_path)
    assert len(embeddings) == len(df_docs), "cached embeddings do not match documents"

    twec = load_twec()
    df_docs["region"] = df_docs["region"].map(REGION_MAP)
    in_window = df_docs["year"].between(*YEARS).values

    fits = {}
    for seed in SEEDS:
        logger.info(f"Seed={seed}: fitting BERTopic...")
        fits[seed] = fit_seed(list(df_docs["doc"]), embeddings, cfg, seed)
    prod_words = pd.read_parquet(os.path.join(BERTOPIC, "bertopic_topic_words.parquet"))
    logger.info(f"Seed={BASE_SEED} reproduces production topics: "
                f"{fits[BASE_SEED][1]['topic'].nunique() == prod_words['topic'].nunique()}")

    overall, yearly, rankings = {}, {}, {}
    for seed, (topics, words) in fits.items():
        labeled, l2w = label_documents(df_docs, topics, words)
        overall[seed], yearly[seed] = prevalence(labeled[in_window])
        rankings[seed] = divergence_ranking(twec, l2w)

    table = {
        "Yearly category shares (Pearson r)":     pairwise(yearly, pearson_aligned),
        "Prevalence ranking, Fed (Spearman rho)": pairwise({s: overall[s]["Fed"] for s in SEEDS}, spearman),
        "Prevalence ranking, ECB (Spearman rho)": pairwise({s: overall[s]["ECB"] for s in SEEDS}, spearman),
    }
    summary = pd.DataFrame({name: mean_median(m) for name, m in table.items()}).T.round(3)
    summary.to_csv(os.path.join(OUT_DIR, "bertopic_seed_summary.csv"))
    logger.info("Table (off-diagonal over seed pairs):\n" + summary.to_string())

    # cited in the text only
    div = mean_median(pairwise(rankings, spearman))
    ranks = pd.DataFrame(rankings).rank(ascending=False).astype("Int64")
    logger.info(f"Divergence ranking (Spearman rho): mean={div['mean']:.3f}, median={div['median']:.3f}")
    logger.info(f"Divergence rank of core topics per seed (1 = most divergent):\n{ranks.loc[CORE].to_string()}")
