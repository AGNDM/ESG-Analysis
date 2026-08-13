#!/usr/bin/env python3
"""Additional unsupervised and comparative NLP analyses for the ESG corpus.

This module complements the auditable, dictionary-guided classifier in
``esg_semantic_pipeline.py``.  It deliberately keeps discovered topics and
predefined ESG themes separate so reviewers can see where the two agree.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import jieba
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from esg_semantic_pipeline import DATA_OUT, FIG_OUT, THEMES, configure_plotting, count_terms

SEED = 42
STOP = {
    "公司", "本公司", "集团", "报告", "年度", "相关", "进行", "以及", "通过", "我们", "管理",
    "the", "and", "of", "to", "in", "for", "our", "we", "on", "is", "a", "that", "with",
    "当社", "および", "また", "する", "いる", "こと", "ため", "取り組み", "グループ", "年度",
}
ESG_DIMENSIONS = {
    "E": ["碳", "排放", "能源", "环境", "气候", "绿色", "循环", "carbon", "emission", "energy", "climate", "environment", "環境", "排出", "エネルギー", "気候"],
    "S": ["员工", "安全", "培训", "人权", "多元", "社区", "employee", "safety", "training", "human rights", "community", "従業員", "安全", "人権", "人材"],
    "G": ["治理", "合规", "风险", "董事会", "反腐", "governance", "compliance", "risk", "board", "ethics", "ガバナンス", "コンプライアンス", "リスク", "取締役"],
}


def tokens(text: str, language: str = "mixed") -> list[str]:
    """Mixed-script tokenizer: CJK 2--4 grams plus Latin words."""
    text = str(text).lower()
    latin = re.findall(r"[a-z][a-z-]{2,}", text)
    if language == "zh":
        chinese = [w.strip() for w in jieba.lcut(text) if re.fullmatch(r"[\u3400-\u9fff]{2,8}", w.strip())]
        return [t for t in latin + chinese if t not in STOP and not t.isdigit()]
    cjk_runs = re.findall(r"[\u3400-\u9fff\u3040-\u30ff]{2,}", text)
    cjk = []
    for run in cjk_runs:
        for n in (2, 3, 4):
            cjk.extend(run[i:i+n] for i in range(max(0, len(run) - n + 1)))
    return [t for t in latin + cjk if t not in STOP and not t.isdigit()]


def top_terms(model: NMF, names: np.ndarray, n: int = 12) -> list[list[str]]:
    return [[names[i] for i in topic.argsort()[::-1][:n]] for topic in model.components_]


def map_topic(terms: list[str]) -> tuple[str, int]:
    scores = {theme: sum(any(term.lower() in x.lower() or x.lower() in term.lower() for x in meta["terms"]) for term in terms) for theme, meta in THEMES.items()}
    theme = max(scores, key=scores.get)
    return (theme, scores[theme]) if scores[theme] else ("未映射/新兴主题", 0)


def fit_language_topics(core: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    topic_rows, assignment_rows = [], []
    for language, frame in core.groupby("language"):
        if len(frame) < 40:
            continue
        n_topics = min(7, max(3, len(frame) // 45))
        lang_tokenizer = lambda text, lang=language: tokens(text, lang)
        vec = TfidfVectorizer(tokenizer=lang_tokenizer, token_pattern=None, lowercase=False, min_df=3, max_df=.82, sublinear_tf=True, max_features=12000)
        x = vec.fit_transform(frame.text.fillna(""))
        nmf = NMF(n_components=n_topics, init="nndsvda", random_state=SEED, max_iter=500, l1_ratio=.15)
        weights = nmf.fit_transform(x)
        discovered = top_terms(nmf, vec.get_feature_names_out())
        for topic_id, terms in enumerate(discovered):
            mapped, overlap = map_topic(terms)
            topic_rows.append({"language": language, "topic_id": topic_id, "topic_label": " / ".join(terms[:5]), "top_terms": " | ".join(terms), "mapped_audited_theme": mapped, "anchor_overlap": overlap, "topic_mass": float(weights[:, topic_id].sum())})
        dominant = weights.argmax(axis=1)
        confidence = weights.max(axis=1) / np.maximum(weights.sum(axis=1), 1e-12)
        for idx, tid, conf in zip(frame.index, dominant, confidence):
            assignment_rows.append({"quote_id": frame.at[idx, "quote_id"], "document_id": frame.at[idx, "document_id"], "company": frame.at[idx, "company"], "language": language, "discovered_topic_id": int(tid), "discovered_topic_confidence": float(conf), "audited_theme": frame.at[idx, "theme"]})
    topics = pd.DataFrame(topic_rows)
    assignments = pd.DataFrame(assignment_rows).merge(topics[["language", "topic_id", "topic_label", "mapped_audited_theme"]], left_on=["language", "discovered_topic_id"], right_on=["language", "topic_id"], how="left")
    assignments["method_agreement"] = assignments.audited_theme.eq(assignments.mapped_audited_theme)
    return topics, assignments


def document_lsa(core: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    doc_language = core.groupby("document_id").language.agg(lambda s: s.mode().iloc[0]).rename("language")
    docs = core.groupby(["document_id", "company"], as_index=False).text.agg(" ".join).merge(doc_language, on="document_id")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_df=.95, sublinear_tf=True, max_features=25000)
    x = vec.fit_transform(docs.text)
    dims = min(6, x.shape[0] - 1, x.shape[1] - 1)
    lsa = TruncatedSVD(n_components=dims, random_state=SEED)
    z = normalize(lsa.fit_transform(x))
    similarities = cosine_similarity(z)
    sim_rows = []
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            sim_rows.append({"document_a": docs.loc[i, "document_id"], "company_a": docs.loc[i, "company"], "language_a": docs.loc[i, "language"], "document_b": docs.loc[j, "document_id"], "company_b": docs.loc[j, "company"], "language_b": docs.loc[j, "language"], "lsa_cosine": float(similarities[i, j]), "same_language": docs.loc[i, "language"] == docs.loc[j, "language"]})
    k = min(4, max(2, len(docs) // 4))
    labels = MiniBatchKMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(z)
    docs = docs.drop(columns="text").assign(lsa_cluster=labels, lsa_x=z[:, 0], lsa_y=z[:, 1] if z.shape[1] > 1 else 0)
    diagnostics = {"lsa_components": dims, "explained_variance": float(lsa.explained_variance_ratio_.sum()), "clusters": k, "silhouette_cosine": float(silhouette_score(z, labels, metric="cosine"))}
    return docs, pd.DataFrame(sim_rows), diagnostics


def distinctive_phrases(core: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    # Restrict this contrast to Chinese-language reports so language is not the result.
    frame = core[(core.language == "zh") & core.disclosure_level.isin(["中国区", "中国企业"])]
    rows = []
    corpora = frame.groupby("disclosure_level").text.agg(" ".join)
    if len(corpora) != 2:
        return pd.DataFrame()
    counts = {group: pd.Series(tokens(text, "zh")).value_counts() for group, text in corpora.items()}
    vocab = sorted(set().union(*[set(s.index) for s in counts.values()]))
    a, b = corpora.index.tolist()
    ca = counts[a].reindex(vocab, fill_value=0).astype(float)
    cb = counts[b].reindex(vocab, fill_value=0).astype(float)
    alpha = .5
    log_odds = np.log((ca + alpha) / (ca.sum() - ca + alpha * len(vocab))) - np.log((cb + alpha) / (cb.sum() - cb + alpha * len(vocab)))
    variance = 1 / (ca + alpha) + 1 / (cb + alpha)
    z = log_odds / np.sqrt(variance)
    for group, scores in [(a, z), (b, -z)]:
        for term, score in scores.nlargest(top_n).items():
            rows.append({"comparison_scope": "仅中文报告：中国区日企 vs 中国企业", "group": group, "phrase": term, "weighted_log_odds_z": float(score), "group_count": int((ca if group == a else cb)[term])})
    return pd.DataFrame(rows)


def text_style(core: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for doc_id, g in core.groupby("document_id"):
        text = " ".join(g.text.astype(str))
        language = g.language.mode().iloc[0]
        toks = tokens(text, language)
        row = {"document_id": doc_id, "company": g.company.iloc[0], "language": g.language.mode().iloc[0], "tokens": len(toks), "lexical_diversity_mattr_proxy": len(set(toks)) / max(len(toks), 1), "mean_chunk_chars": float(g.char_count.mean()), "numeric_chunks_share": float((g.number_count > 0).mean()), "action_chunks_share": float((g.action_hits > 0).mean()), "aspiration_chunks_share": float((g.aspiration_hits > 0).mean())}
        chars = max(g.char_count.sum(), 1)
        for dim, terms in ESG_DIMENSIONS.items():
            row[f"{dim}_hits_per_10k"] = sum(count_terms(t, terms) for t in g.text) / chars * 10000
        rows.append(row)
    return pd.DataFrame(rows)


def make_figure(topics: pd.DataFrame, distinctive: pd.DataFrame) -> None:
    configure_plotting()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    show = topics.sort_values("topic_mass", ascending=False).head(12).sort_values("topic_mass")
    axes[0].barh(show.language + " · " + show.topic_label.str.slice(0, 27), show.topic_mass, color="#0E7490")
    axes[0].set_title("NMF 无监督发现主题（跨语言分别建模）", fontweight="bold")
    axes[0].set_xlabel("主题权重")
    if len(distinctive):
        d = distinctive.groupby("group", group_keys=False).head(8).sort_values("weighted_log_odds_z")
        colors = d.group.map({"中国区": "#22A477", "中国企业": "#E89B2D"})
        axes[1].barh(d.group + " · " + d.phrase, d.weighted_log_odds_z, color=colors)
        axes[1].set_title("中文报告组间差异短语（加权 log-odds）", fontweight="bold")
        axes[1].set_xlabel("区分强度 z")
    fig.tight_layout()
    fig.savefig(FIG_OUT / "advanced_nlp_topics_distinctive.png", bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    chunks = pd.read_csv(DATA_OUT / "chunks_scored.csv.gz")
    core = chunks[chunks.analysis_scope.eq("core")].copy()
    topics, assignments = fit_language_topics(core)
    doc_lsa, similarities, diagnostics = document_lsa(core)
    distinctive = distinctive_phrases(core)
    style = text_style(core)
    topics.to_csv(DATA_OUT / "discovered_topics_nmf.csv", index=False, encoding="utf-8-sig")
    assignments.to_csv(DATA_OUT / "topic_method_agreement.csv.gz", index=False, encoding="utf-8-sig", compression="gzip")
    doc_lsa.to_csv(DATA_OUT / "document_lsa_clusters.csv", index=False, encoding="utf-8-sig")
    similarities.to_csv(DATA_OUT / "document_semantic_similarity.csv", index=False, encoding="utf-8-sig")
    distinctive.to_csv(DATA_OUT / "distinctive_phrases_zh.csv", index=False, encoding="utf-8-sig")
    style.to_csv(DATA_OUT / "linguistic_style_metrics.csv", index=False, encoding="utf-8-sig")
    make_figure(topics, distinctive)
    result = {**diagnostics, "nmf_topics": int(len(topics)), "topic_assignments": int(len(assignments)), "mapped_topic_share": float(topics.mapped_audited_theme.ne("未映射/新兴主题").mean()), "chunk_method_agreement": float(assignments.method_agreement.mean()), "distinctive_phrase_scope": "Chinese-language reports only"}
    (DATA_OUT / "advanced_nlp_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    run()
