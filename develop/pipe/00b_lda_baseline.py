"""
LDA vs BERTopic topic quality benchmark (Table 3), with variability over seeds.

Trains LDA (static) on the same preprocessed corpus and compares seven topic
quality metrics with BERTopic's topics. Both methods assign fixed, time-invariant
topic identities; the difference is representational — neural sentence embeddings
(BERTopic) vs. bag-of-words co-occurrence statistics (LDA).

Each model is evaluated under the five seeds used for the TWEC and BERTopic
stability checks (Editor, R3 point 2):
  BERTopic  the seed runs fitted by 06b_bertopic_seed_stability.py (UMAP random_state),
            read from data/06_robustness/bertopic_runs/. Raw topics are labeled with
            the LabelAssigner rule (first label with similarity > tau, tau* fixed at its
            production value) and the words of each category are the top TOP_N_WORDS by
            summed c-TF-IDF weight over its topics. K is the number of categories that
            receive at least one topic in the run (11 in the production run).
  LDA       K = K_TOPICS = 11 topics, the number of thematic categories used in the paper,
            random_state = seed.
The production runs (BERTopic seed 1, LDA seed 42) reproduce the round-2 Table 3.

Outputs in data/00b_dtm_baseline/
  coherence_runs.csv        metrics of every run
  coherence_comparison.csv  mean, standard deviation and 95% CI half-width over the five seeds
  tab_coherence.tex         Table 3 (mean +- half-width of the 95% CI, significance-based bold)
  topic_words.csv           topic words of the production runs
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import glob
import json
import numpy as np
import pandas as pd
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel, Word2Vec
from itertools import combinations
from sentence_transformers import util as st_util
from scipy.stats import t as t_dist, ttest_ind
from sklearn.metrics.pairwise import cosine_distances

from develop.utils.paths import DATA
from develop.utils.logger import LoggerManager
from develop.core.vectors_flags.label_assinger import LabelAssigner

log_mgr = LoggerManager(name="lda_baseline", log_file="00b_lda_baseline.log", clear_log=True)
logger = log_mgr.get_logger()

CORPUS_DIR   = os.path.join(DATA, "00_preprocessed_corpus")
COMPASS_PATH = os.path.join(DATA, "03_twec", "compass.model")
OUT_DIR      = os.path.join(DATA, "00b_dtm_baseline")
LDA_RUNS_DIR = os.path.join(OUT_DIR, "lda_runs")
BT_RUNS_DIR  = os.path.join(DATA, "06_robustness", "bertopic_runs")   # written by 06b
BT_ROUND2    = os.path.join(OUT_DIR, "bertopic_labels.json")          # round-2 BERTopic words, check only

K_TOPICS     = 11
TOP_N_WORDS  = 10
LDA_PASSES   = 10
SEEDS        = [1, 42, 456, 789, 1000]   # same seeds as the TWEC and BERTopic stability checks
TAU          = 0.30                      # production tau*, fixed across runs as in 06b
PROD_SEED    = {"BERTopic": 1, "LDA": 42}

METRICS       = ["C_v", "NPMI", "Emb. coherence", "Diversity", "Uniqueness", "Overlap", "DB"]
HIGHER_BETTER = ["C_v", "NPMI", "Emb. coherence", "Diversity", "Uniqueness"]

os.makedirs(LDA_RUNS_DIR, exist_ok=True)


# ── Corpus loading ─────────────────────────────────────────────────────────────

def load_corpus():
    docs, year_list = [], []
    for path in sorted(glob.glob(os.path.join(CORPUS_DIR, "*.txt"))):
        year = int(os.path.basename(path)[:4])
        paras = [p.strip().split()
                 for p in open(path, encoding="utf-8").read().split("\n\n")
                 if p.strip()]
        docs.extend(paras)
        year_list.extend([year] * len(paras))
    return docs, year_list


# ── BERTopic topic words ───────────────────────────────────────────────────────

SYNTHETIC_MAPPING = {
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


def bertopic_category_words(tw, tau=TAU):
    """Words of each category for one BERTopic run. Each raw topic, encoded as its word
    list string, gets the first label whose similarity exceeds tau (LabelAssigner rule);
    the words of a category are the top TOP_N_WORDS by c-TF-IDF weight summed over its topics."""
    tw = tw[tw["topic"] != -1]
    topic_to_words = tw.sort_values("prob", ascending=False).groupby("topic")["word"].apply(list)

    la = LabelAssigner.get_instance()
    strings = topic_to_words.astype(str).apply(la._clean_word)
    sims = st_util.cos_sim(la.label_embs, la.model.encode(list(strings), convert_to_numpy=True)).numpy()
    topic_to_cat = {}
    for i, topic in enumerate(topic_to_words.index):
        label = next((la.labels[j] for j in range(len(la.labels)) if sims[j, i] > tau), None)
        if label is not None:
            topic_to_cat[topic] = SYNTHETIC_MAPPING[label]

    label_to_words = {}
    for cat in sorted(set(topic_to_cat.values())):
        word_prob = {}
        for topic in sorted(t for t, c in topic_to_cat.items() if c == cat):
            for word, prob in tw.loc[tw["topic"] == topic, ["word", "prob"]].itertuples(index=False):
                word_prob[word] = word_prob.get(word, 0) + prob
        label_to_words[cat] = sorted(word_prob, key=lambda x: -word_prob[x])[:TOP_N_WORDS]
    return label_to_words


# ── LDA topic words ────────────────────────────────────────────────────────────

def lda_topic_words(seed, bow_corpus, dictionary):
    """Top TOP_N_WORDS words of each LDA topic; the model is cached per seed."""
    path = os.path.join(LDA_RUNS_DIR, f"lda_seed{seed}.model")
    lda = LdaModel.load(path) if os.path.exists(path) else None
    if lda is not None and lda.num_topics == K_TOPICS:
        logger.info(f"LDA seed={seed}: loaded from cache")
    else:
        logger.info(f"LDA seed={seed}: training (K={K_TOPICS}, passes={LDA_PASSES})...")
        lda = LdaModel(corpus=bow_corpus, id2word=dictionary,
                       num_topics=K_TOPICS, passes=LDA_PASSES, random_state=seed)
        lda.save(path)
    return [[w for w, _ in lda.show_topic(t, topn=TOP_N_WORDS)] for t in range(K_TOPICS)]


def name_lda_topics(lda_words):
    """Greedy one-to-one matching of LDA topics to the category labels (for topic_words.csv
    only; the metrics do not depend on the names)."""
    la = LabelAssigner.get_instance()
    topic_embs = la.model.encode([" ".join(w) for w in lda_words], convert_to_numpy=True)
    sim_matrix = st_util.cos_sim(la.label_embs, topic_embs).numpy()   # (n_labels, K)
    named, labels_left, topics_left = {}, set(range(len(la.labels))), set(range(len(lda_words)))
    while topics_left:
        _, l, t = max((sim_matrix[l, t], l, t) for l in labels_left for t in topics_left)
        named[SYNTHETIC_MAPPING.get(la.labels[l], f"Topic_{t}")] = lda_words[t]
        labels_left.discard(l)
        topics_left.discard(t)
    return named


# ── Coherence ─────────────────────────────────────────────────────────────────

def cv_coherence(topic_word_lists, tokenized_docs, dictionary):
    valid = [[w for w in ws if w in dictionary.token2id] for ws in topic_word_lists]
    valid = [ws for ws in valid if len(ws) >= 5]
    if not valid:
        return float("nan")
    cm = CoherenceModel(topics=valid, texts=tokenized_docs,
                        dictionary=dictionary, coherence="c_v")
    return cm.get_coherence()


def embedding_coherence(topic_word_lists, wv):
    """Mean pairwise cosine similarity between topic word vectors (averaged across topics).
    Uses the TWEC compass word vectors — the same embedding space as the paper."""
    topic_scores = []
    for words in topic_word_lists:
        vecs = [wv[w] for w in words if w in wv]
        if len(vecs) < 2:
            continue
        vecs = np.array(vecs)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.where(norms == 0, 1, norms)
        pairs = list(combinations(range(len(vecs)), 2))
        sims = [float(vecs[i] @ vecs[j]) for i, j in pairs]
        topic_scores.append(np.mean(sims))
    return float(np.mean(topic_scores)) if topic_scores else float("nan")


def npmi_coherence(topic_word_lists, tokenized_docs, dictionary):
    valid = [[w for w in ws if w in dictionary.token2id] for ws in topic_word_lists]
    valid = [ws for ws in valid if len(ws) >= 2]
    if not valid:
        return float("nan")
    cm = CoherenceModel(topics=valid, texts=tokenized_docs,
                        dictionary=dictionary, coherence="c_npmi")
    return cm.get_coherence()


def topic_diversity(topic_word_lists):
    """Fraction of unique words across all topic top-N lists."""
    all_words = [w for ws in topic_word_lists for w in ws]
    if not all_words:
        return float("nan")
    return len(set(all_words)) / len(all_words)


def topic_uniqueness(topic_word_lists):
    """Mean fraction of each topic's words that appear in no other topic."""
    word_counts = {}
    for ws in topic_word_lists:
        for w in ws:
            word_counts[w] = word_counts.get(w, 0) + 1
    scores = []
    for ws in topic_word_lists:
        if not ws:
            continue
        unique_frac = sum(1 for w in ws if word_counts[w] == 1) / len(ws)
        scores.append(unique_frac)
    return float(np.mean(scores)) if scores else float("nan")


def pairwise_overlap(topic_word_lists):
    """Mean Jaccard similarity between all topic pairs (lower = more distinct)."""
    pairs = list(combinations(range(len(topic_word_lists)), 2))
    if not pairs:
        return float("nan")
    sims = []
    for i, j in pairs:
        a, b = set(topic_word_lists[i]), set(topic_word_lists[j])
        union = a | b
        sims.append(len(a & b) / len(union) if union else 0.0)
    return float(np.mean(sims))


def davies_bouldin_cosine(topic_word_lists, wv):
    """Davies-Bouldin index with cosine distance, using TWEC compass word vectors.
    Each topic's words form a cluster; lower = better-separated topics."""
    embs, labels = [], []
    for i, words in enumerate(topic_word_lists):
        for w in words:
            if w in wv:
                embs.append(wv[w])
                labels.append(i)
    if len(set(labels)) < 2:
        return float("nan")
    embs   = np.array(embs)
    labels = np.array(labels)
    unique = np.unique(labels)
    centroids  = np.stack([embs[labels == k].mean(axis=0) for k in unique])
    dists_to_c = cosine_distances(embs, centroids)
    s = np.array([dists_to_c[labels == k, i].mean() for i, k in enumerate(unique)])
    c_dists = cosine_distances(centroids)
    np.fill_diagonal(c_dists, np.inf)
    R = ((s[:, None] + s[None, :]) / c_dists).max(axis=1)
    return float(R.mean())


def topic_quality(word_lists, docs, dictionary, wv):
    return {
        "C_v":            cv_coherence(word_lists, docs, dictionary),
        "NPMI":           npmi_coherence(word_lists, docs, dictionary),
        "Emb. coherence": embedding_coherence(word_lists, wv),
        "Diversity":      topic_diversity(word_lists),
        "Uniqueness":     topic_uniqueness(word_lists),
        "Overlap":        pairwise_overlap(word_lists),
        "DB":             davies_bouldin_cosine(word_lists, wv),
    }


# ── Table 3 ───────────────────────────────────────────────────────────────────

def ci95(x):
    """Half-width of the 95% confidence interval of the mean (t distribution)."""
    return t_dist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def save_latex(summary, runs):
    """Mean +- half-width of the 95% CI over the seeds. The better mean of a metric is in
    bold only if the difference between the two methods is significant at the 5% level
    (Welch t-test over the seeds)."""
    bold = {}
    for m in METRICS:
        b, l = runs.loc[runs["Method"] == "BERTopic", m], runs.loc[runs["Method"] == "LDA", m]
        p = ttest_ind(b, l, equal_var=False).pvalue
        better = "BERTopic" if (b.mean() > l.mean()) == (m in HIGHER_BETTER) else "LDA"
        bold[m] = better if p < 0.05 else None
        logger.info(f"{m}: Welch p={p:.4f}, better={better}, bold={bold[m]}")

    def k_cell(method):
        lo, hi = int(summary.loc[method, ("K", "min")]), int(summary.loc[method, ("K", "max")])
        return str(lo) if lo == hi else f"{lo}--{hi}"

    # metrics as rows, methods as columns: seven "mean +- CI" cells do not fit the page width in a row
    row_labels = {"C_v": r"$C_v$", "NPMI": "NPMI", "Emb. coherence": "Embedding coherence",
                  "Diversity": "Diversity", "Uniqueness": "Uniqueness", "Overlap": "Overlap", "DB": "DB"}
    methods = list(summary.index)
    lines = [
        r"\begin{table}[h!]", r"\centering", r"\small",
        r"\begin{tabular}{l" + "c" * len(methods) + "}", r"\toprule",
        "Metric & " + " & ".join(methods) + r" \\",
        r"\midrule",
        "$K$ & " + " & ".join(k_cell(meth) for meth in methods) + r" \\",
    ]
    for m in METRICS:
        cells = []
        for meth in methods:
            s = rf"{summary.loc[meth, (m, 'mean')]:.3f} $\pm$ {summary.loc[meth, (m, 'ci95')]:.3f}"
            cells.append(r"\textbf{" + s + "}" if bold[m] == meth else s)
        lines.append(f"{row_labels[m]} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Topic quality comparison between BERTopic and LDA (same corpus). Values are means "
        r"over five random seeds (1, 42, 456, 789, 1000) $\pm$ the half-width of the 95\% confidence "
        r"interval (t distribution). Bold marks the better method where the difference between the two "
        r"methods is significant at the 5\% level (Welch t-test over the five seeds). "
        rf"LDA is trained with $K={K_TOPICS}$ topics, the number of thematic categories used in the paper. "
        r"For BERTopic, $K$ is the number of categories that receive at least one topic in a run "
        rf"({K_TOPICS} in the production run). "
        r"$C_v$ and NPMI measure token co-occurrence coherence and inherently favour bag-of-words "
        r"models such as LDA. Embedding coherence is the mean pairwise cosine similarity of topic "
        r"word vectors in the TWEC compass space, the same embedding space used in the paper. "
        r"Diversity is the fraction of unique words across all topic word lists. "
        r"Uniqueness is the mean fraction of each topic's words that appear in no other topic. "
        r"Overlap is the mean Jaccard similarity between topic pairs (lower = more distinct). "
        r"DB is the Davies-Bouldin index \citep{davies1979cluster} computed with cosine distance in "
        r"the TWEC compass space (lower = better-separated topics). "
        r"Higher values are better for all metrics except Overlap and DB.}",
        r"\label{tab:coherence_comparison}",
        r"\end{table}",
    ]
    tex_path = os.path.join(OUT_DIR, "tab_coherence.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"Saved {tex_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Loading corpus...")
    docs, year_list = load_corpus()
    logger.info(f"  {len(docs):,} paragraphs across {len(set(year_list))} years")

    dictionary = corpora.Dictionary(docs)
    dictionary.filter_extremes(no_below=10, no_above=0.2)
    bow_corpus = [dictionary.doc2bow(d) for d in docs]
    logger.info(f"  Dictionary: {len(dictionary):,} tokens after filtering")

    logger.info("Loading TWEC compass for embedding coherence...")
    wv = Word2Vec.load(COMPASS_PATH).wv
    logger.info(f"  Compass vocab: {len(wv):,} words")

    rows, prod_words = [], {}

    # ── BERTopic: the seed runs of 06b ────────────────────────────────────────
    for seed in SEEDS:
        path = os.path.join(BT_RUNS_DIR, f"seed_{seed}_words.parquet")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing: run 06b_bertopic_seed_stability.py first")
        cat_words = bertopic_category_words(pd.read_parquet(path))
        if seed == PROD_SEED["BERTopic"]:
            prod_words["BERTopic"] = cat_words
        q = topic_quality(list(cat_words.values()), docs, dictionary, wv)
        rows.append({"Method": "BERTopic", "seed": seed, "K": len(cat_words), **q})
        logger.info(f"BERTopic seed={seed} K={len(cat_words)}  " +
                    "  ".join(f"{m}={v:.4f}" for m, v in q.items()))

    if os.path.exists(BT_ROUND2):
        with open(BT_ROUND2) as f:
            same = json.load(f) == prod_words["BERTopic"]
        logger.info(f"BERTopic seed={PROD_SEED['BERTopic']} words identical to the round-2 Table 3: {same}")

    # ── LDA ───────────────────────────────────────────────────────────────────
    for seed in SEEDS:
        lda_words = lda_topic_words(seed, bow_corpus, dictionary)
        if seed == PROD_SEED["LDA"]:
            prod_words["LDA"] = name_lda_topics(lda_words)
        q = topic_quality(lda_words, docs, dictionary, wv)
        rows.append({"Method": "LDA", "seed": seed, "K": K_TOPICS, **q})
        logger.info(f"LDA seed={seed} K={K_TOPICS}  " +
                    "  ".join(f"{m}={v:.4f}" for m, v in q.items()))

    # ── Save ──────────────────────────────────────────────────────────────────
    runs = pd.DataFrame(rows).round(4)   # table built from the same values as coherence_runs.csv
    runs.to_csv(os.path.join(OUT_DIR, "coherence_runs.csv"), index=False)
    logger.info("Production runs (round-2 Table 3):\n" + runs[
        [runs.loc[i, "seed"] == PROD_SEED[runs.loc[i, "Method"]] for i in runs.index]
    ].round(4).to_string(index=False))

    summary = pd.concat({
        **{m: runs.groupby("Method")[m].agg(mean="mean", sd="std", ci95=ci95) for m in METRICS},
        "K": runs.groupby("Method")["K"].agg(["min", "max"]),
    }, axis=1)
    flat = summary.copy()
    flat.columns = [f"{a}_{b}" for a, b in flat.columns]
    flat.round(4).to_csv(os.path.join(OUT_DIR, "coherence_comparison.csv"))
    logger.info("Mean and standard deviation over seeds:\n" + flat.round(4).T.to_string())
    save_latex(summary, runs)

    cats = sorted(set(prod_words["BERTopic"]) | set(prod_words["LDA"]))
    pd.DataFrame({
        "topic":          cats,
        "BERTopic_words": [", ".join(prod_words["BERTopic"].get(c, [])) for c in cats],
        "LDA_words":      [", ".join(prod_words["LDA"].get(c, [])) for c in cats],
    }).to_csv(os.path.join(OUT_DIR, "topic_words.csv"), index=False)
    logger.info("Saved topic_words.csv")
    logger.info("Done.")
