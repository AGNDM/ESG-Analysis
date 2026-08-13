#!/usr/bin/env python3
"""Auditable multilingual semantic analysis for the ESG report corpus.

The pipeline deliberately separates document selection, text quality, semantic
classification, scoring, and evidence export. Every derived claim retains a
file and page reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pymupdf as fitz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "esg_semantic"
DATA_OUT = OUT / "data"
FIG_OUT = OUT / "figures"
MODEL_NAME = "intfloat/multilingual-e5-small"
RANDOM_SEED = 42


@dataclass(frozen=True)
class DocumentSpec:
    document_id: str
    company: str
    company_group: str
    country_group: str
    disclosure_level: str
    industry_pair: str
    report_year: int
    language_hint: str
    report_type: str
    analysis_scope: str
    path: str
    source_url: str = ""
    selection_note: str = ""


def core_specs() -> list[DocumentSpec]:
    s = "sheet_link_downloads"
    return [
        DocumentSpec("panasonic_cn_2025", "松下中国", "松下", "日本", "中国区", "动力电池/电子制造", 2025, "zh", "可持续发展报告", "core", f"{s}/01_松下/中国松下2025可持续发展报告.pdf", selection_note="最新中国区完整报告"),
        DocumentSpec("panasonic_hq_2025", "松下全球", "松下", "日本", "总部/全球", "动力电池/电子制造", 2025, "en", "Sustainability Data Book", "core", f"{s}/01_松下/sdb2025e.pdf", selection_note="最新可用全球英文披露"),
        DocumentSpec("hitachi_cn_2022", "日立中国", "日立", "日本", "中国区", "智能制造/数字化", 2022, "zh", "可持续发展报告", "core", f"{s}/02_日立中国/csr2022.pdf", selection_note="最新可稳定提取的中国区完整报告；2023-2025 下载不完整"),
        DocumentSpec("hitachi_hq_2025", "日立全球", "日立", "日本", "总部/全球", "智能制造/数字化", 2025, "ja", "Sustainability Report", "core", f"{s}/03_日立全球/ja_sustainability2025.pdf", selection_note="最新总部完整报告"),
        DocumentSpec("mitsubishi_cn_2022", "三菱电机中国入口", "三菱电机", "日本", "中国区入口", "工业自动化", 2022, "en", "Sustainability Report", "core", "core_reports_supplement/mitsubishi_electric_2022_sustainability.pdf", source_url="https://www.mitsubishielectric.com.cn/zh/about/local/environment/reports/", selection_note="中国官网入口提供的英文集团披露，非中国经营边界"),
        DocumentSpec("mitsubishi_hq_2023", "三菱电机全球", "三菱电机", "日本", "总部/全球", "工业自动化", 2023, "en", "Sustainability Report", "core", f"{s}/05_三菱电机全球/sustainability2023.pdf", selection_note="最新可比的完整可持续发展报告"),
        DocumentSpec("fanuc_hq_2025", "发那科全球", "发那科", "日本", "总部/全球", "工业机器人", 2025, "en", "Sustainability Report", "core", f"{s}/06_发那科/sustainabilityreport2025_e.pdf"),
        DocumentSpec("yaskawa_hq_2025", "安川电机全球", "安川电机", "日本", "总部/全球", "工业机器人", 2025, "ja", "Integrated Report", "core", f"{s}/07_安川电机/YR2025J_A4.pdf"),
        DocumentSpec("honda_hq_2025", "本田全球", "本田", "日本", "总部/全球", "汽车/移动出行", 2025, "en", "ESG Report", "core", f"{s}/08_本田中国/df9e67d04de6921b4267b4a520ee5d63.pdf", selection_note="中国官网提供的全球英文报告；未发现中国经营边界完整报告"),
        DocumentSpec("saic_2025", "上汽集团", "上汽集团", "中国", "中国企业", "汽车/移动出行", 2025, "zh", "ESG报告", "core", f"{s}/11_上汽集团/2025.pdf"),
        DocumentSpec("catl_2025", "宁德时代", "宁德时代", "中国", "中国企业", "动力电池/电子制造", 2025, "zh", "ESG报告", "core", f"{s}/12_宁德时代/20260331120958_q7ox7p1k6m.pdf"),
        DocumentSpec("inovance_2024", "汇川技术", "汇川技术", "中国", "中国企业", "工业自动化", 2024, "zh", "可持续发展报告", "core", "core_reports_supplement/inovance_2024_sustainability.pdf", source_url="https://static.cninfo.com.cn/finalpage/2025-04-29/1223371291.PDF"),
        DocumentSpec("step_2025", "新时达", "新时达", "中国", "中国企业", "工业机器人", 2025, "zh", "社会责任报告", "core", f"{s}/14_新时达/1225101849.PDF", selection_note="披露类型与同行 ESG 报告不同，评分置信度下调"),
    ]


def longitudinal_specs() -> list[DocumentSpec]:
    s = "sheet_link_downloads"
    specs: list[DocumentSpec] = []
    for year in range(2019, 2025):
        names = {
            2019: "中国松下可持续发展报告2019-完整版.pdf",
            2020: "中国松下可持续发展报告2020_完整版_.pdf",
            2021: "中国松下可持续发展报告2021完整版-0920.pdf",
            2022: "中国松下可持续发展报告2022_完整版_-更新.pdf",
            2023: "完整浏览版-中国松下可持续发展报告2023.pdf",
            2024: "完整浏览版-中国松下可持续发展报告2024.pdf",
        }
        specs.append(DocumentSpec(f"panasonic_cn_{year}_trend", "松下中国", "松下", "日本", "中国区", "动力电池/电子制造", year, "zh", "可持续发展报告", "longitudinal", f"{s}/01_松下/{names[year]}"))
    for year in range(2019, 2025):
        specs.append(DocumentSpec(f"fanuc_{year}_trend", "发那科全球", "发那科", "日本", "总部/全球", "工业机器人", year, "en", "Sustainability Report", "longitudinal", f"{s}/06_发那科/sustainabilityreport{year}_e.pdf"))
    for year in (2023, 2024):
        specs.append(DocumentSpec(f"saic_{year}_trend", "上汽集团", "上汽集团", "中国", "中国企业", "汽车/移动出行", year, "zh", "ESG报告", "longitudinal", f"{s}/11_上汽集团/{year}.pdf"))
    catl = {
        2019: "20200914212100_ady1acjvns.pdf",
        2020: "20211020162903_ugmls6osai.pdf",
        2021: "20220428215203_h9mf7mrpcf.pdf",
        2022: "20230317104831_5qetsv0yiw.pdf",
        2023: "20240325134840_tj6tqjtfjl.pdf",
        2024: "20250328110514_yhfqo19im4.pdf",
    }
    for year, name in catl.items():
        specs.append(DocumentSpec(f"catl_{year}_trend", "宁德时代", "宁德时代", "中国", "中国企业", "动力电池/电子制造", year, "zh", "ESG报告", "longitudinal", f"{s}/12_宁德时代/{name}"))
    return specs


THEMES = {
    "气候与能源": {
        "anchor": "climate change greenhouse gas carbon neutrality energy efficiency renewable energy 气候变化 温室气体 碳中和 能源效率 再生可能エネルギー 気候変動 脱炭素",
        "terms": ["碳", "气候", "温室气体", "能源", "绿电", "carbon", "climate", "emission", "energy", "renewable", "気候", "排出", "エネルギー", "脱炭素"],
    },
    "循环经济与资源": {
        "anchor": "circular economy recycling waste water resource efficiency 循环经济 回收 废弃物 水资源 資源循環 廃棄物 リサイクル 水資源",
        "terms": ["循环", "回收", "废弃物", "水资源", "recycl", "waste", "water", "resource", "循環", "廃棄物", "水資源"],
    },
    "污染与自然": {
        "anchor": "pollution prevention biodiversity ecosystem nature environmental compliance 污染防治 生物多样性 生态保护 汚染 生物多様性 自然資本",
        "terms": ["污染", "生物多样性", "生态", "自然", "pollution", "biodiversity", "ecosystem", "nature", "汚染", "生物多様性", "自然資本"],
    },
    "员工与职业安全": {
        "anchor": "employee development occupational health and safety training talent 员工发展 职业健康 安全生产 培训 従業員 労働安全衛生 人材育成",
        "terms": ["员工", "职业健康", "安全生产", "培训", "employee", "occupational", "safety", "training", "従業員", "労働安全", "人材育成"],
    },
    "人权与多元包容": {
        "anchor": "human rights diversity equity inclusion labor rights 人权 多元 包容 劳工权益 人権 多様性 包摂 労働者",
        "terms": ["人权", "多元", "包容", "劳工", "human rights", "diversity", "inclusion", "labor", "人権", "多様性", "包摂", "労働"],
    },
    "产品责任与创新": {
        "anchor": "product quality safety responsible innovation customer privacy 产品质量 产品安全 技术创新 客户责任 製品品質 安全 イノベーション 顧客",
        "terms": ["产品质量", "产品安全", "创新", "客户", "product quality", "product safety", "innovation", "customer", "製品品質", "イノベーション", "顧客"],
    },
    "供应链尽责": {
        "anchor": "responsible supply chain supplier due diligence responsible minerals 供应链 供应商 尽职调查 负责任矿产 サプライチェーン 調達 デューデリジェンス",
        "terms": ["供应链", "供应商", "尽职调查", "矿产", "supply chain", "supplier", "due diligence", "mineral", "サプライチェーン", "調達"],
    },
    "商业道德与合规": {
        "anchor": "business ethics compliance anti corruption whistleblowing integrity 商业道德 合规 反腐败 举报 誠実 コンプライアンス 腐敗防止 通報",
        "terms": ["合规", "反腐", "廉洁", "举报", "compliance", "anti-corruption", "ethics", "whistle", "コンプライアンス", "腐敗", "通報"],
    },
    "治理与风险": {
        "anchor": "corporate governance board risk management internal control materiality 公司治理 董事会 风险管理 内部控制 重要性 コーポレートガバナンス 取締役会 リスク管理",
        "terms": ["治理", "董事会", "风险管理", "内控", "governance", "board", "risk management", "internal control", "ガバナンス", "取締役", "リスク管理"],
    },
    "数据安全与隐私": {
        "anchor": "data security cyber security privacy artificial intelligence governance 数据安全 网络安全 隐私 人工智能治理 情報セキュリティ 個人情報 AIガバナンス",
        "terms": ["数据安全", "网络安全", "隐私", "人工智能治理", "data security", "cyber security", "privacy", "artificial intelligence governance", "情報セキュリティ", "個人情報", "AIガバナンス"],
    },
}

ASPIRATION_TERMS = ["致力于", "力争", "愿景", "承诺", "目标", "will", "aim", "commit", "target", "目指", "方針", "目標"]
ACTION_TERMS = ["实施", "建立", "开展", "投入", "完成", "降低", "提升", "implemented", "established", "invested", "reduced", "achieved", "実施", "構築", "投資", "削減", "達成"]
ASSURANCE_TERMS = ["鉴证", "审验", "第三方核查", "独立保证", "assurance", "verified", "third-party", "保証", "第三者検証"]
LOCAL_TERMS = ["中国", "上海", "北京", "深圳", "人民币", "双碳", "中国证监会", "china", "shanghai", "beijing", "中国国内"]
INDUSTRY_TERMS = {
    "动力电池/电子制造": ["电池", "储能", "回收", "矿产", "battery", "energy storage", "電池", "蓄電"],
    "工业自动化": ["自动化", "伺服", "变频器", "智能制造", "automation", "factory automation", "自動化", "FAシステム"],
    "工业机器人": ["机器人", "工业机器人", "robot", "robotics", "ロボット"],
    "汽车/移动出行": ["汽车", "新能源车", "道路安全", "出行", "vehicle", "mobility", "automotive", "自動車", "モビリティ"],
    "智能制造/数字化": ["智能制造", "数字化", "工业互联网", "digital", "smart manufacturing", "デジタル", "Lumada"],
}


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def text_quality(text: str) -> tuple[float, float]:
    if not text:
        return 0.0, 1.0
    meaningful = len(re.findall(r"[A-Za-z\u3400-\u9fff\u3040-\u30ff]", text))
    replacement = text.count("�") + len(re.findall(r"[\ue000-\uf8ff]", text))
    return meaningful / max(len(text), 1), replacement / max(len(text), 1)


def language_guess(text: str, hint: str) -> str:
    sample = text[:20000]
    ja = len(re.findall(r"[\u3040-\u30ff]", sample))
    zh = len(re.findall(r"[\u4e00-\u9fff]", sample))
    en = len(re.findall(r"[A-Za-z]", sample))
    if ja > 40:
        return "ja"
    if zh > en * 0.25:
        return "zh"
    if en > 100:
        return "en"
    return hint


def split_chunks(text: str, max_chars: int = 1100, overlap: int = 140) -> list[str]:
    paragraphs = [clean_text(p) for p in re.split(r"\n\s*\n|(?<=[。！？.!?])\s+", text) if clean_text(p)]
    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            if len(para) >= 80:
                chunks.append(para)
            continue
        step = max_chars - overlap
        for start in range(0, len(para), step):
            chunk = para[start:start + max_chars]
            if len(chunk) >= 80:
                chunks.append(chunk)
            if start + max_chars >= len(para):
                break
    return chunks


def count_terms(text: str, terms: Iterable[str]) -> int:
    low = text.lower()
    return sum(low.count(term.lower()) for term in terms)


def build_registry(specs: list[DocumentSpec]) -> pd.DataFrame:
    rows = []
    seen_hashes: dict[str, str] = {}
    for spec in specs:
        path = ROOT / spec.path
        row = asdict(spec)
        row.update({"exists": path.exists(), "sha256": "", "duplicate_of": "", "pages": 0, "file_size": 0})
        if path.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            row["sha256"] = digest
            row["duplicate_of"] = seen_hashes.get(digest, "")
            seen_hashes.setdefault(digest, spec.document_id)
            row["file_size"] = path.stat().st_size
            try:
                row["pages"] = fitz.open(path).page_count
            except Exception:
                row["exists"] = False
        rows.append(row)
    return pd.DataFrame(rows)


def extract_documents(registry: pd.DataFrame, max_core: int, max_longitudinal: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    chunk_rows: list[dict] = []
    quality_rows: list[dict] = []
    for row in registry.itertuples(index=False):
        if not row.exists or row.duplicate_of:
            continue
        path = ROOT / row.path
        doc = fitz.open(path)
        doc_chunks: list[dict] = []
        full_text_parts: list[str] = []
        for page_no, page in enumerate(doc, 1):
            text = clean_text(page.get_text("text"))
            full_text_parts.append(text)
            for chunk_no, chunk in enumerate(split_chunks(text), 1):
                doc_chunks.append({
                    "document_id": row.document_id, "company": row.company, "company_group": row.company_group,
                    "country_group": row.country_group, "disclosure_level": row.disclosure_level,
                    "industry_pair": row.industry_pair, "report_year": row.report_year,
                    "analysis_scope": row.analysis_scope, "language": language_guess(chunk, row.language_hint),
                    "page_no": page_no, "chunk_no": chunk_no, "text": chunk, "char_count": len(chunk),
                })
        full_text = "\n".join(full_text_parts)
        readable, replacement = text_quality(full_text)
        limit = max_core if row.analysis_scope == "core" else max_longitudinal
        if len(doc_chunks) > limit:
            indices = np.linspace(0, len(doc_chunks) - 1, limit, dtype=int)
            doc_chunks = [doc_chunks[i] for i in indices]
        chunk_rows.extend(doc_chunks)
        quality_rows.append({
            "document_id": row.document_id, "company": row.company, "pages": doc.page_count,
            "extracted_chars": len(full_text), "readable_char_ratio": readable,
            "replacement_char_ratio": replacement, "sampled_chunks": len(doc_chunks),
            "text_quality_status": "pass" if readable >= 0.25 and replacement <= 0.01 else "review",
        })
    return pd.DataFrame(chunk_rows), pd.DataFrame(quality_rows)


def lexical_scores(texts: list[str]) -> np.ndarray:
    scores = np.zeros((len(texts), len(THEMES)), dtype=float)
    for i, text in enumerate(texts):
        for j, meta in enumerate(THEMES.values()):
            scores[i, j] = math.log1p(count_terms(text, meta["terms"]))
    row_max = scores.max(axis=1, keepdims=True)
    return np.divide(scores, row_max, out=np.zeros_like(scores), where=row_max > 0)


def semantic_scores(texts: list[str], model_name: str, batch_size: int) -> tuple[np.ndarray, str]:
    if model_name.startswith("lexical"):
        return lexical_scores(texts), "lexical-audited"
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        anchors = ["query: " + meta["anchor"] for meta in THEMES.values()]
        anchor_embeddings = model.encode(anchors, normalize_embeddings=True, show_progress_bar=False)
        text_embeddings = model.encode(["passage: " + t for t in texts], normalize_embeddings=True, batch_size=batch_size, show_progress_bar=True)
        return cosine_similarity(text_embeddings, anchor_embeddings), model_name
    except Exception as exc:
        print(f"Embedding model unavailable; using audited lexical fallback: {type(exc).__name__}: {exc}")
        return lexical_scores(texts), "lexical-fallback"


def classify_chunks(chunks: pd.DataFrame, model_name: str, batch_size: int) -> tuple[pd.DataFrame, str]:
    texts = chunks["text"].fillna("").tolist()
    theme_names = list(THEMES)
    semantic, used_model = semantic_scores(texts, model_name, batch_size)
    lexical = lexical_scores(texts)
    combined = 0.78 * semantic + 0.22 * lexical
    raw_hits = np.array([[count_terms(text, meta["terms"]) for meta in THEMES.values()] for text in texts], dtype=float)
    totals = raw_hits.sum(axis=1)
    if used_model in {"lexical-fallback", "lexical-audited"}:
        combined = raw_hits
    top_idx = combined.argmax(axis=1)
    top_score = combined.max(axis=1)
    second = np.partition(combined, -2, axis=1)[:, -2]
    chunks = chunks.copy()
    chunks["theme"] = [theme_names[i] if totals[row] > 0 else "其他/低置信" for row, i in enumerate(top_idx)]
    if used_model in {"lexical-fallback", "lexical-audited"}:
        chunks["theme_confidence"] = np.divide(top_score, totals, out=np.zeros_like(top_score), where=totals > 0)
        chunks["theme_margin"] = np.divide(top_score - second, totals, out=np.zeros_like(top_score), where=totals > 0)
    else:
        chunks["theme_confidence"] = top_score
        chunks["theme_margin"] = top_score - second
    chunks["lexicon_hits"] = totals.astype(int)
    chunks["number_count"] = [len(re.findall(r"(?<!\w)\d+(?:[.,]\d+)?%?", t)) for t in texts]
    chunks["year_target_count"] = [len(re.findall(r"20(?:2\d|3\d|4\d|50)", t)) for t in texts]
    chunks["aspiration_hits"] = [count_terms(t, ASPIRATION_TERMS) for t in texts]
    chunks["action_hits"] = [count_terms(t, ACTION_TERMS) for t in texts]
    chunks["assurance_hits"] = [count_terms(t, ASSURANCE_TERMS) for t in texts]
    chunks["local_hits"] = [count_terms(t, LOCAL_TERMS) for t in texts]
    chunks["industry_hits"] = [count_terms(t, INDUSTRY_TERMS.get(industry, [])) for t, industry in zip(texts, chunks["industry_pair"])]
    chunks["evidence_stage"] = np.select(
        [chunks["assurance_hits"] > 0, (chunks["number_count"] > 0) & (chunks["action_hits"] > 0), chunks["action_hits"] > 0, chunks["aspiration_hits"] > 0],
        ["外部鉴证", "量化结果", "行动/制度", "愿景/承诺"], default="一般叙述",
    )
    chunks["quote_id"] = [f"{doc}-p{page}-c{chunk}" for doc, page, chunk in zip(chunks.document_id, chunks.page_no, chunks.chunk_no)]
    return chunks, used_model


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-12))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def aggregate(chunks: pd.DataFrame, registry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    theme = chunks.groupby(["document_id", "theme"]).size().rename("chunk_count").reset_index()
    totals = theme.groupby("document_id")["chunk_count"].transform("sum")
    theme["theme_share"] = theme["chunk_count"] / totals
    metrics = chunks.groupby("document_id").agg(
        chunks=("text", "size"), chars=("char_count", "sum"), numeric_mentions=("number_count", "sum"),
        target_mentions=("year_target_count", "sum"), aspiration_hits=("aspiration_hits", "sum"),
        action_hits=("action_hits", "sum"), assurance_hits=("assurance_hits", "sum"),
        local_hits=("local_hits", "sum"), industry_hits=("industry_hits", "sum"),
        avg_theme_confidence=("theme_confidence", "mean"), avg_theme_margin=("theme_margin", "mean"),
    ).reset_index()
    metrics["numeric_per_10k"] = metrics.numeric_mentions / metrics.chars * 10000
    metrics["targets_per_10k"] = metrics.target_mentions / metrics.chars * 10000
    metrics["actions_per_10k"] = metrics.action_hits / metrics.chars * 10000
    metrics["assurance_per_10k"] = metrics.assurance_hits / metrics.chars * 10000
    metrics["local_per_10k"] = metrics.local_hits / metrics.chars * 10000
    metrics["industry_per_10k"] = metrics.industry_hits / metrics.chars * 10000
    metrics["claim_evidence_gap"] = metrics.aspiration_hits / (metrics.action_hits + metrics.numeric_mentions + 1)
    coverage = theme.query("theme_share >= 0.015 and theme != '其他/低置信'").groupby("document_id").size().rename("covered_themes").reset_index()
    metrics = metrics.merge(coverage, on="document_id", how="left").fillna({"covered_themes": 0})
    metrics = metrics.merge(registry[["document_id", "company", "company_group", "country_group", "disclosure_level", "industry_pair", "report_year", "report_type", "analysis_scope", "selection_note"]], on="document_id", how="left")

    def pct(series: pd.Series, cap: float | None = None) -> pd.Series:
        x = series.clip(upper=cap) if cap else series
        lo, hi = x.quantile(0.05), x.quantile(0.95)
        if hi <= lo:
            return pd.Series(50.0, index=series.index)
        return ((x - lo) / (hi - lo) * 100).clip(0, 100)

    core_mask = metrics.analysis_scope == "core"
    core = metrics.loc[core_mask].copy()
    core["披露完整性"] = core.covered_themes / len(THEMES) * 100
    core["量化与目标"] = 0.65 * pct(core.numeric_per_10k) + 0.35 * pct(core.targets_per_10k)
    core["行动与结果"] = pct(core.actions_per_10k)
    gov_share = theme[theme.theme.isin(["治理与风险", "商业道德与合规"])].groupby("document_id").theme_share.sum()
    core["治理与鉴证"] = 0.65 * core.document_id.map(gov_share).fillna(0).clip(upper=0.25) / 0.25 * 100 + 0.35 * pct(core.assurance_per_10k)
    core["本土化"] = pct(core.local_per_10k)
    core.loc[core.disclosure_level == "总部/全球", "本土化"] = np.nan
    core["行业重大性"] = pct(core.industry_per_10k)
    weights = {"披露完整性": 20, "量化与目标": 25, "行动与结果": 20, "治理与鉴证": 15, "本土化": 10, "行业重大性": 10}
    weighted = pd.DataFrame({k: core[k] * w for k, w in weights.items()})
    available_weights = pd.DataFrame({k: core[k].notna() * w for k, w in weights.items()}).sum(axis=1)
    core["综合披露分"] = weighted.sum(axis=1, skipna=True) / available_weights
    core["评分覆盖率"] = available_weights / 100
    core["置信等级"] = np.select(
        [(core.avg_theme_margin >= 0.35) & (core.chunks >= 90), (core.avg_theme_margin >= 0.18) & (core.chunks >= 50)],
        ["高", "中"], default="低",
    )
    lower_confidence = core.report_type.str.contains("Data Book|Integrated|社会责任", case=False, na=False) | core.selection_note.fillna("").str.contains("非中国经营边界|未发现中国经营边界")
    core.loc[lower_confidence & (core["置信等级"] == "高"), "置信等级"] = "中"

    pivot = theme.pivot(index="document_id", columns="theme", values="theme_share").fillna(0)
    align_rows = []
    for group in ["松下", "日立", "三菱电机"]:
        ids = registry[(registry.company_group == group) & (registry.analysis_scope == "core")].document_id.tolist()
        if len(ids) == 2 and all(i in pivot.index for i in ids):
            align_rows.append({"company_group": group, "document_a": ids[0], "document_b": ids[1], "js_divergence": js_divergence(pivot.loc[ids[0]].values, pivot.loc[ids[1]].values), "semantic_alignment": 1 - js_divergence(pivot.loc[ids[0]].values, pivot.loc[ids[1]].values)})
    alignment = pd.DataFrame(align_rows)
    trend = metrics[metrics.analysis_scope == "longitudinal"].sort_values(["company_group", "report_year"])
    return theme, core.sort_values("综合披露分", ascending=False), alignment, trend


def evidence_table(chunks: pd.DataFrame, n_per_doc: int = 3) -> pd.DataFrame:
    ranked = chunks.assign(
        evidence_score=chunks.number_count * 0.8 + chunks.action_hits * 1.2 + chunks.assurance_hits * 2 + chunks.theme_margin * 10
    ).sort_values(["document_id", "evidence_score"], ascending=[True, False])
    cols = ["quote_id", "document_id", "company", "report_year", "page_no", "theme", "evidence_stage", "theme_confidence", "theme_margin", "text"]
    return ranked.groupby("document_id", group_keys=False).head(n_per_doc)[cols]


def validation_sample(chunks: pd.DataFrame, n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    groups = []
    per_theme = max(1, n // len(THEMES))
    for _, g in chunks[chunks.analysis_scope == "core"].groupby("theme"):
        idx = rng.choice(g.index, size=min(per_theme, len(g)), replace=False)
        groups.append(g.loc[idx])
    sample = pd.concat(groups).head(n).copy()
    sample["human_theme"] = ""
    sample["human_accept"] = ""
    sample["review_note"] = ""
    return sample[["quote_id", "document_id", "company", "page_no", "language", "theme", "theme_confidence", "theme_margin", "text", "human_theme", "human_accept", "review_note"]]


def configure_plotting() -> None:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            fm.fontManager.addfont(path)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False, "figure.dpi": 160})


def make_figures(theme: pd.DataFrame, scores: pd.DataFrame, alignment: pd.DataFrame, trend: pd.DataFrame) -> None:
    configure_plotting()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    core_ids = scores.document_id.tolist()
    heat = theme[theme.document_id.isin(core_ids)].pivot(index="document_id", columns="theme", values="theme_share").fillna(0)
    labels = scores.set_index("document_id").company.to_dict()
    heat.index = [labels.get(i, i) for i in heat.index]
    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(heat.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=max(0.22, float(heat.values.max())))
    ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(heat.index)), heat.index, fontsize=9)
    ax.set_title("核心报告语义主题结构（按报告内文本块占比）", fontweight="bold")
    fig.colorbar(im, ax=ax, label="主题占比")
    fig.tight_layout()
    fig.savefig(FIG_OUT / "theme_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    dims = ["披露完整性", "量化与目标", "行动与结果", "治理与鉴证", "本土化", "行业重大性"]
    show = scores.head(10).copy().sort_values("综合披露分")
    fig, ax = plt.subplots(figsize=(11, 6.5))
    left = np.zeros(len(show))
    colors = ["#164E63", "#0E7490", "#0891B2", "#22C55E", "#84CC16", "#F59E0B"]
    for dim, color in zip(dims, colors):
        vals = show[dim].fillna(0).values / len(dims)
        ax.barh(show.company, vals, left=left, label=dim, color=color)
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xlabel("六维透明评分（视觉等权展示；正式总分使用方案权重）")
    ax.set_title("核心企业披露能力画像", fontweight="bold")
    ax.legend(ncol=3, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_OUT / "scorecard.png", bbox_inches="tight")
    plt.close(fig)

    if not alignment.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        bars = ax.bar(alignment.company_group, alignment.semantic_alignment, color=["#0E7490", "#22C55E", "#F59E0B"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("主题分布一致性（1 - JSD）")
        ax.set_title("日企中国区入口披露与总部披露的一致性", fontweight="bold")
        ax.bar_label(bars, fmt="%.2f")
        fig.tight_layout()
        fig.savefig(FIG_OUT / "local_global_alignment.png", bbox_inches="tight")
        plt.close(fig)

    if not trend.empty:
        fig, ax = plt.subplots(figsize=(10.5, 5.5))
        for company, g in trend.groupby("company"):
            ax.plot(g.report_year, g.numeric_per_10k, marker="o", label=company)
        ax.set_xlabel("报告年度")
        ax.set_ylabel("每万字数字/指标提及")
        ax.set_title("纵向披露量化密度（公司内部趋势）", fontweight="bold")
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG_OUT / "longitudinal_quantification.png", bbox_inches="tight")
        plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    np.random.seed(RANDOM_SEED)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    specs = core_specs() + longitudinal_specs()
    registry = build_registry(specs)
    registry.to_csv(DATA_OUT / "document_registry.csv", index=False, encoding="utf-8-sig")
    chunks, quality = extract_documents(registry, args.max_core_chunks, args.max_longitudinal_chunks)
    chunks, used_model = classify_chunks(chunks, args.model, args.batch_size)
    theme, scores, alignment, trend = aggregate(chunks, registry)
    evidence = evidence_table(chunks)
    validation = validation_sample(chunks)
    chunks.to_csv(DATA_OUT / "chunks_scored.csv.gz", index=False, encoding="utf-8-sig", compression="gzip")
    quality.to_csv(DATA_OUT / "text_quality_audit.csv", index=False, encoding="utf-8-sig")
    theme.to_csv(DATA_OUT / "theme_distribution.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(DATA_OUT / "company_scorecard.csv", index=False, encoding="utf-8-sig")
    alignment.to_csv(DATA_OUT / "local_global_alignment.csv", index=False, encoding="utf-8-sig")
    trend.to_csv(DATA_OUT / "longitudinal_metrics.csv", index=False, encoding="utf-8-sig")
    evidence.to_csv(DATA_OUT / "evidence_quotes.csv", index=False, encoding="utf-8-sig")
    validation.to_csv(DATA_OUT / "manual_validation_sample.csv", index=False, encoding="utf-8-sig")
    make_figures(theme, scores, alignment, trend)
    summary = {
        "model_requested": args.model, "model_used": used_model, "random_seed": RANDOM_SEED,
        "registered_documents": int(len(registry)), "available_documents": int(registry.exists.sum()),
        "core_documents": int((registry.analysis_scope == "core").sum()), "sampled_chunks": int(len(chunks)),
        "text_quality_pass": int((quality.text_quality_status == "pass").sum()),
        "top_score_company": scores.iloc[0].company if len(scores) else "",
        "mean_claim_evidence_gap": float(scores.claim_evidence_gap.mean()) if len(scores) else None,
        "limitations": [
            "Scores describe disclosure quality, not real-world ESG performance.",
            "Mitsubishi Electric China and Honda China portals expose group-level rather than China-boundary reports.",
            "Nissan China, BYD, and Shanghai Electric standalone reports were not included when official files were not reliably downloadable.",
            "Manual validation columns are exported blank for reviewer completion; model confidence is reported separately.",
        ],
    }
    (DATA_OUT / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-core-chunks", type=int, default=150)
    parser.add_argument("--max-longitudinal-chunks", type=int, default=70)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
