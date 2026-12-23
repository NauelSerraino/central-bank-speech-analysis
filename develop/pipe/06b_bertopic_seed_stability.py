"""
BERTopic stability (Reviewer #1 R2 point 2, Reviewer #2 R3 points 1-3).

Re-fits BERTopic with the production configuration in two ways
  seed   the five seeds used for TWEC, changing only the UMAP random_state
         (HDBSCAN and c-TF-IDF are deterministic, document embeddings are cached)
  order  five random permutations of the document order, UMAP seed fixed at the
         production value (the embeddings are permuted together with the documents)
Labels are assigned as in 05_final_output.py with tau* fixed at the production
value, so differences come from the seed or the document order only.

Every run is cached in data/06_robustness/bertopic_runs/ (document topics in the
original document order, topic words), and reused by 00b_lda_baseline.py for the
variability of Table 3.

Outputs in data/06_robustness/
  bertopic_runs_overview.csv      topics, noise share and categories per run
  bertopic_stability_pairs.csv    every pairwise comparison, long format
  bertopic_stability_summary.csv  mean / median / min per block and measure
  tab_bertopic_stability.tex      Table A2 in the paper
  bertopic_category_stability.csv / tab_bertopic_category_stability.tex
                                  per production category, share of its documents that keep
                                  the category in the re-fitted runs (documents clustered in both)
  bertopic_divergence_ranks.csv / tab_bertopic_divergence_ranks.tex
                                  ECB-Fed divergence rank of every category in every run
Blocks: the 10 pairs of seed runs, and each permutation against the production run.
Measures, per pair of runs
  ARI, topics / categories    Adjusted Rand Index (Hubert and Arabie, 1985) of the
                              document assignments, on all documents (HDBSCAN noise is
                              one more cluster) and on the documents clustered in both runs
  yearly category shares      Pearson r of the region x year x category shares
  prevalence ranking Fed/ECB  Spearman rho and Kendall tau-b of the categories ranked by share
  divergence ranking          Spearman rho and Kendall tau-b of the ECB-Fed divergence
                              ranking

The seed-1 run is the production configuration: its document counts per year,
region and topic are checked against data/01_bertopic.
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
from scipy.stats import kendalltau
from sentence_transformers import util
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_distances

from develop.utils.paths import DATA
from develop.utils.logger import LoggerManager
from develop.core.vectors_flags.label_assinger import LabelAssigner

log_mgr = LoggerManager(name="bertopic_seed", log_file="06b_bertopic_seed_stability.log", clear_log=True)
logger  = log_mgr.get_logger()

# ── paths ──────────────────────────────────────────────────────────────────────
OUT_DIR   = os.path.join(DATA, "06_robustness")
RUNS_DIR  = os.path.join(OUT_DIR, "bertopic_runs")
BERTOPIC  = os.path.join(DATA, "01_bertopic")
METRICS   = os.path.join(DATA, "04_create_metrics")
CORPUS    = os.path.join(DATA, "00_preprocessed_corpus")
GRID_CFG  = os.path.join(DATA, "bertopic_grid", "best_config.json")
os.makedirs(RUNS_DIR, exist_ok=True)

# ── constants ──────────────────────────────────────────────────────────────────
SEEDS      = [1, 42, 456, 789, 1000]
PERM_SEEDS = [1, 42, 456, 789, 1000]  # seeds of the document-order permutations
TAU        = 0.30                     # production tau*
BASE_SEED  = 1
BASE_RUN   = f"seed_{BASE_SEED}"
YEARS      = (2000, 2025)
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


def get_run(name, docs, embeddings, cfg, seed, perm_seed=None):
    """Fit one run, or load it from RUNS_DIR if it was fitted with the same settings.
    With perm_seed, BERTopic sees the documents in a random order; the returned
    topics are always in the original document order."""
    t_path = os.path.join(RUNS_DIR, f"{name}_topics.npy")
    w_path = os.path.join(RUNS_DIR, f"{name}_words.parquet")
    m_path = os.path.join(RUNS_DIR, f"{name}_meta.json")
    meta = {"config": cfg, "umap_seed": seed, "perm_seed": perm_seed, "n_docs": len(docs)}
    if all(os.path.exists(p) for p in (t_path, w_path, m_path)):
        with open(m_path) as f:
            if json.load(f) == meta:
                logger.info(f"{name}: loaded from cache")
                return np.load(t_path), pd.read_parquet(w_path)

    logger.info(f"{name}: fitting BERTopic (UMAP seed={seed}, permutation seed={perm_seed})...")
    if perm_seed is None:
        topics, words = fit_seed(docs, embeddings, cfg, seed)
    else:
        perm = np.random.default_rng(perm_seed).permutation(len(docs))
        topics_perm, words = fit_seed([docs[i] for i in perm], embeddings[perm], cfg, seed)
        topics = np.empty_like(topics_perm)
        topics[perm] = topics_perm          # back to the original document order
    np.save(t_path, topics)
    words.to_parquet(w_path, index=False)
    with open(m_path, "w") as f:
        json.dump(meta, f)
    return topics, words


def check_production(df_docs, topics):
    """The production run must reproduce the saved counts per year, region and topic."""
    prod = pd.read_parquet(os.path.join(BERTOPIC, "bertopic_topic_counts_year_region.parquet"))
    run = (df_docs[["year", "region"]].assign(topic=topics)
           .groupby(["year", "region", "topic"]).size().rename("count").reset_index())
    merged = prod.merge(run, on=["year", "region", "topic"], how="outer",
                        suffixes=("_prod", "_run")).fillna(0)
    n_diff = int((merged["count_prod"] != merged["count_run"]).sum())
    if n_diff:
        logger.warning(f"{BASE_RUN} does NOT reproduce production: {n_diff} year-region-topic counts differ")
    else:
        logger.info(f"{BASE_RUN} reproduces the production counts per year, region and topic exactly")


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


# ── per-run description ────────────────────────────────────────────────────────

def prevalence(labeled):
    """Category shares over labeled docs, per region (overall) and per region-year."""
    lab = labeled[~labeled["category"].isin(["noise", "unlabeled"])]
    overall = (lab.groupby(["region", "category"]).size()
                  .groupby(level=0).transform(lambda s: s / s.sum()))
    yearly = (lab.groupby(["region", "year", "category"]).size()
                 .groupby(level=[0, 1]).transform(lambda s: s / s.sum()))
    return overall, yearly


def describe_run(df_docs, topics, words, twec, in_window):
    labeled, l2w = label_documents(df_docs, topics, words)
    overall, yearly = prevalence(labeled[in_window])
    cats = labeled["category"].values
    present = set(cats) - {"noise", "unlabeled"}
    return {
        "topic": topics, "category": cats, "overall": overall, "yearly": yearly,
        "divergence": divergence_ranking(twec, l2w),
        "overview": {
            "topics":             int(len(np.unique(topics[topics != -1]))),
            "noise_share":        round(float(np.mean(topics == -1)), 4),
            "labeled_share":      round(float(np.mean(~np.isin(cats, ["noise", "unlabeled"]))), 4),
            "categories":         len(present),
            "missing_categories": ", ".join(sorted(set(SYNTHETIC.values()) - present)),
        },
    }


# ── comparison measures ────────────────────────────────────────────────────────

def spearman(a, b):
    idx = a.index.union(b.index)
    return a.reindex(idx).rank().corr(b.reindex(idx).rank(), method="pearson")


def kendall(a, b):
    """Kendall tau-b (accounts for ties) over the categories present in both runs."""
    idx = a.index.intersection(b.index)
    return kendalltau(a[idx].values, b[idx].values)[0]


def pearson_aligned(a, b):
    idx = a.index.union(b.index)
    return a.reindex(idx, fill_value=0).corr(b.reindex(idx, fill_value=0))


def clustered_in_both(a, b):
    return (a["topic"] != -1) & (b["topic"] != -1)


def ari(level, clustered_only):
    def fn(a, b):
        x, y = a[level], b[level]
        if clustered_only:
            keep = clustered_in_both(a, b)
            x, y = x[keep], y[keep]
        return adjusted_rand_score(x, y)
    return fn


# name: (function of two described runs, label in the LaTeX table or None if not in the table)
MEASURES = {
    "ARI, topics (all documents)":              (ari("topic", False),    r"ARI, BERTopic topics (all documents)"),
    "ARI, topics (clustered in both runs)":     (ari("topic", True),     r"ARI, BERTopic topics (clustered in both runs)"),
    "ARI, categories (all documents)":          (ari("category", False), r"ARI, categories (all documents)"),
    "ARI, categories (clustered in both runs)": (ari("category", True),  r"ARI, categories (clustered in both runs)"),
    "Share of documents clustered in both runs":
        (lambda a, b: float(np.mean(clustered_in_both(a, b))), r"Share of documents clustered in both runs"),
    "Yearly category shares (Pearson r)":
        (lambda a, b: pearson_aligned(a["yearly"], b["yearly"]), r"Yearly category shares (Pearson $r$)"),
    "Prevalence ranking, Fed (Spearman rho)":
        (lambda a, b: spearman(a["overall"]["Fed"], b["overall"]["Fed"]), r"Prevalence ranking, Fed (Spearman $\rho$)"),
    "Prevalence ranking, Fed (Kendall tau-b)":
        (lambda a, b: kendall(a["overall"]["Fed"], b["overall"]["Fed"]), r"Prevalence ranking, Fed (Kendall $\tau_b$)"),
    "Prevalence ranking, ECB (Spearman rho)":
        (lambda a, b: spearman(a["overall"]["ECB"], b["overall"]["ECB"]), r"Prevalence ranking, ECB (Spearman $\rho$)"),
    "Prevalence ranking, ECB (Kendall tau-b)":
        (lambda a, b: kendall(a["overall"]["ECB"], b["overall"]["ECB"]), r"Prevalence ranking, ECB (Kendall $\tau_b$)"),
    "Divergence ranking (Spearman rho)":
        (lambda a, b: spearman(a["divergence"], b["divergence"]), r"ECB--Fed divergence ranking (Spearman $\rho$)"),
    "Divergence ranking (Kendall tau-b)":
        (lambda a, b: kendall(a["divergence"], b["divergence"]), r"ECB--Fed divergence ranking (Kendall $\tau_b$)"),
}


def save_latex(summary, n_pairs):
    blocks = {
        "Random seed":    f"Random seed ({n_pairs['Random seed']} pairs of runs)",
        "Document order": f"Document order ({n_pairs['Document order']} permutations vs.\\ production run)",
    }
    lines = [
        r"\begin{table}[h!]",
        r"    \centering",
        r"    \caption{BERTopic stability. Agreement between runs re-fitted under five UMAP random seeds "
        r"(1, 42, 456, 789, 1000), compared pairwise, and under five random permutations of the document "
        r"order with seed$=1$, each compared with the production run. $\tau^*=0.30$ is kept fixed. "
        r"ARI is the Adjusted Rand Index of the document assignments, computed on all documents, with the "
        r"HDBSCAN noise class treated as a cluster, and on the documents clustered in both runs. "
        r"The production model uses seed$=1$.}",
        r"    \label{tab:bertopic_stability}",
        r"    \begin{tabular}{l c c c}",
        r"        \hline",
        r"        \textbf{Measure} & \textbf{Mean} & \textbf{Median} & \textbf{Min} \\",
        r"        \hline",
    ]
    for block, title in blocks.items():
        lines.append(f"        \\multicolumn{{4}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for measure, (_, label) in MEASURES.items():
            if label is None:
                continue
            row = summary.loc[(block, measure)]
            lines.append(f"        {label} & {row['mean']:.3f} & {row['median']:.3f} & {row['min']:.3f} \\\\")
        lines.append(r"        \hline")
    lines += [r"    \end{tabular}", r"\end{table}"]
    path = os.path.join(OUT_DIR, "tab_bertopic_stability.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"LaTeX table saved: {path}")


def category_stability(res):
    """For the documents of each production category that are clustered in both runs,
    share assigned to the same category in each re-fitted run (mean and min per block)."""
    base = res[BASE_RUN]
    others = {"seed":  [f"seed_{s}" for s in SEEDS if s != BASE_SEED],
              "order": [f"order_{p}" for p in PERM_SEEDS]}
    clustered = base["topic"] != -1
    rows = []
    for cat in pd.Series(base["category"][clustered]).value_counts().index:
        in_cat = clustered & (base["category"] == cat)
        row = {"category": cat,
               "topics":   int(len(np.unique(base["topic"][in_cat]))),
               "docs":     int(in_cat.sum())}
        for block, names in others.items():
            kept = [np.mean(res[n]["category"][in_cat & (res[n]["topic"] != -1)] == cat) for n in names]
            row[f"kept_{block}_mean"] = round(float(np.mean(kept)), 3)
            row[f"kept_{block}_min"]  = round(float(np.min(kept)), 3)
        row["absent_in"] = sum(cat not in set(res[n]["category"]) for names in others.values() for n in names)
        rows.append(row)
    out = pd.DataFrame(rows)
    out = pd.concat([out[out["category"] != "unlabeled"], out[out["category"] == "unlabeled"]])
    out.to_csv(os.path.join(OUT_DIR, "bertopic_category_stability.csv"), index=False)
    logger.info("Category stability vs the production run (docs clustered in both runs):\n" + out.to_string(index=False))

    n_runs = sum(len(v) for v in others.values())
    lines = [
        r"\begin{table}[h!]",
        r"    \centering",
        r"    \caption{BERTopic stability by category. For the documents of each category in the production "
        r"run (seed$=1$) that are clustered in both runs, share assigned to the same category in the "
        r"re-fitted runs, mean and minimum (in parentheses) over the four other seeds and over the five "
        r"permutations of the document order. Topics and documents refer to the production run. Absent is "
        rf"the number of the {n_runs} re-fitted runs in which no topic is assigned to the category.}}",
        r"    \label{tab:bertopic_category_stability}",
        r"    \begin{tabular}{l r r c c c}",
        r"        \hline",
        r"        \textbf{Category} & \textbf{Topics} & \textbf{Docs} & \textbf{Seed} & \textbf{Order} & \textbf{Absent} \\",
        r"        \hline",
    ]
    for _, r in out.iterrows():
        name = "Unlabeled" if r["category"] == "unlabeled" else r["category"]
        lines.append(f"        {name} & {r['topics']} & {r['docs']:,} "
                     f"& {r['kept_seed_mean']:.2f} ({r['kept_seed_min']:.2f}) "
                     f"& {r['kept_order_mean']:.2f} ({r['kept_order_min']:.2f}) & {r['absent_in']} \\\\")
    lines += [r"        \hline", r"    \end{tabular}", r"\end{table}"]
    path = os.path.join(OUT_DIR, "tab_bertopic_category_stability.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"LaTeX table saved: {path}")


def divergence_ranks(res):
    """ECB-Fed divergence rank of every category in every run (1 = most divergent)."""
    names = [f"seed_{s}" for s in SEEDS] + [f"order_{p}" for p in PERM_SEEDS]
    ranks = (pd.DataFrame({n: res[n]["divergence"] for n in names})
               .rank(ascending=False).astype("Int64")
               .sort_values(BASE_RUN))
    ranks.to_csv(os.path.join(OUT_DIR, "bertopic_divergence_ranks.csv"))
    logger.info(f"Divergence rank per run (1 = most divergent):\n{ranks.to_string()}")

    seeds_hdr = " & ".join(str(s) for s in SEEDS)
    order_hdr = " & ".join(str(p) for p in PERM_SEEDS)
    lines = [
        r"\begin{table}[h!]",
        r"    \centering",
        r"    \caption{ECB--Fed divergence rank of each category across BERTopic runs (1 = most divergent), "
        r"with $\tau^*=0.30$ fixed. Seed$=1$ is the production run, and the document-order runs use seed$=1$ "
        r"with the permutation seed shown in the header. -- indicates that no topic is assigned to the "
        r"category in that run.}",
        r"    \label{tab:bertopic_divergence_ranks}",
        r"    \begin{tabular}{l " + "c " * len(names) + "}",
        r"        \hline",
        rf"        & \multicolumn{{{len(SEEDS)}}}{{c}}{{\textbf{{UMAP seed}}}} "
        rf"& \multicolumn{{{len(PERM_SEEDS)}}}{{c}}{{\textbf{{Document order}}}} \\",
        rf"        \textbf{{Category}} & {seeds_hdr} & {order_hdr} \\",
        r"        \hline",
    ]
    for topic, row in ranks.iterrows():
        cells = " & ".join("--" if pd.isna(v) else str(int(v)) for v in row)
        lines.append(f"        {topic} & {cells} \\\\")
    lines += [r"        \hline", r"    \end{tabular}", r"\end{table}"]
    path = os.path.join(OUT_DIR, "tab_bertopic_divergence_ranks.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"LaTeX table saved: {path}")


# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    with open(GRID_CFG) as f:
        cfg = json.load(f)
    logger.info(f"Production config: {cfg} | seeds: {SEEDS} | permutation seeds: {PERM_SEEDS}")

    df_docs = load_documents(CORPUS, cfg["paragraphs_per_doc"])
    emb_path = os.path.join(BERTOPIC, f"doc_embeddings_p{cfg['paragraphs_per_doc']}.npy")
    embeddings = np.load(emb_path)
    assert len(embeddings) == len(df_docs), "cached embeddings do not match documents"
    docs = list(df_docs["doc"])
    logger.info(f"{len(docs):,} documents")

    # ── fits ──
    runs = {f"seed_{s}": get_run(f"seed_{s}", docs, embeddings, cfg, s) for s in SEEDS}
    runs.update({f"order_{p}": get_run(f"order_{p}", docs, embeddings, cfg, BASE_SEED, perm_seed=p)
                 for p in PERM_SEEDS})
    check_production(df_docs, runs[BASE_RUN][0])

    # ── per-run description ──
    twec = load_twec()
    df_docs["region"] = df_docs["region"].map(REGION_MAP)
    in_window = df_docs["year"].between(*YEARS).values
    res = {name: describe_run(df_docs, topics, words, twec, in_window)
           for name, (topics, words) in runs.items()}

    overview = pd.DataFrame({name: r["overview"] for name, r in res.items()}).T
    overview.to_csv(os.path.join(OUT_DIR, "bertopic_runs_overview.csv"))
    logger.info("Runs:\n" + overview.to_string())

    # ── pairwise comparisons ──
    pairs  = [("Random seed", f"seed_{a}", f"seed_{b}") for a, b in itertools.combinations(SEEDS, 2)]
    pairs += [("Document order", f"order_{p}", BASE_RUN) for p in PERM_SEEDS]
    pairs_df = pd.DataFrame([
        {"block": block, "run_a": a, "run_b": b, "measure": m, "value": fn(res[a], res[b])}
        for block, a, b in pairs for m, (fn, _) in MEASURES.items()
    ])
    pairs_df.to_csv(os.path.join(OUT_DIR, "bertopic_stability_pairs.csv"), index=False)

    summary = (pairs_df.groupby(["block", "measure"], sort=False)["value"]
                       .agg(["mean", "median", "min"]).round(3))
    summary.to_csv(os.path.join(OUT_DIR, "bertopic_stability_summary.csv"))
    logger.info("Summary over pairs of runs:\n" + summary.to_string())
    save_latex(summary, pairs_df.drop_duplicates(["block", "run_a", "run_b"]).groupby("block").size())

    category_stability(res)
    divergence_ranks(res)
