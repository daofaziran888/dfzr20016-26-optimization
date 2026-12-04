"""意图预测领域服务：TF-IDF 文本分类 + 置信度阈值 + 低置信度转人工复核。"""
from __future__ import annotations

from collections import Counter
from math import log, sqrt
import re
from typing import Any

from app.services.base import BaseModuleService
from app.services.case_credential import (
    SOURCE_CASE,
    SOURCE_LABEL,
    SOURCE_REVIEW,
)
from app.store import store


def _tokenize(text: str) -> Counter:
    """中文按 bigram 切词，英文按单词切词。"""
    chunks = re.findall(r"[㐀-鿿]+|[a-z0-9]+", text.lower())
    tokens: Counter = Counter()
    for chunk in chunks:
        if chunk.isascii() or len(chunk) == 1:
            tokens[chunk] += 1
        else:
            for i in range(len(chunk) - 1):
                tokens[chunk[i : i + 2]] += 1
    return tokens


def _tfidf_vector(counts: Counter, doc_count: int, freq: Counter) -> dict[str, float]:
    return {
        t: (1 + log(n)) * (1 + log((1 + doc_count) / (1 + freq[t])))
        for t, n in counts.items()
    }


def _cosine_sim(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(v * b.get(t, 0) for t, v in a.items())
    na = sqrt(sum(v * v for v in a.values()))
    nb = sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _get_threshold(param_name: str, default: float) -> float:
    """从阈值配置模块读取配置值，未配置时使用默认值。"""
    for row in store.rows("threshold"):
        if row.get("参数名称") == param_name and row.get("status") == "已确认":
            try:
                return float(row.get("当前阈值", default))
            except (ValueError, TypeError):
                return default
    return default


class IntentPredictService(BaseModuleService):
    MODULE = "intent_predict"
    ENTITY = "预测结果"
    OPERATION_TERM = "确认预测"
    ACTION_HOLD = None
    LIST_FIELDS = ["原始咨询", "预测分类", "置信度分数", "预测时间", "登记编号", "负责人", "生效版本", "备注说明", "参考来源"]
    REQUIRED_FIELDS = ["原始咨询", "预测分类", "置信度分数"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"确认预测": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        """确认预测时封存关联凭据：已办完的结论不再随案例去向变化。"""
        with store.edit(self.MODULE):
            entry, msg = self._run_action(entry_id, action)
        if entry and action == "确认预测":
            from app.services.case_credential import CaseCredentialService
            CaseCredentialService().mark_confirmed_for_inquiry(entry.get("关联咨询", ""))
        return entry, msg

    def _build_examples(
        self, pinned: list[dict[str, Any]] | None
    ) -> tuple[list[tuple[str, str]], dict[tuple[str, str], list[dict[str, str]]]]:
        """构建训练语料并登记每个样本的来源来历。

        来源分两条互不相干的链路：
        - 案例材料（相似案例/咨询记录）：撤回后不进入新预测，取用凭据可固定；
        - 独立训练标注（标注工具/复核回流）：只受自身状态影响，同文仍参与打分。
        同一 (分类, 文本) 去重保留全部来源，避免刷新前后回执对不上。
        """
        examples: list[tuple[str, str]] = []
        provenance: dict[tuple[str, str], list[dict[str, str]]] = {}

        def add(label: str, text: str, source: str, ref_no: str) -> None:
            label, text = (label or "").strip(), (text or "").strip()
            if not label or not text:
                return
            key = (label, text)
            origin = {"source_type": source, "来源登记编号": ref_no}
            if key not in provenance:
                examples.append(key)
                provenance[key] = [origin]
            elif origin not in provenance[key]:
                provenance[key].append(origin)

        # 1. 已确认意图类别与关键词库
        categories = [
            row for row in store.rows("category")
            if row.get("status") == "已确认" and row.get("启用状态") == "已启用"
        ]
        cat_keywords: dict[str, list[str]] = {}
        for cat in categories:
            cat_name = cat.get("类别名称", "")
            cat_keywords.setdefault(cat_name, [])
            kw_set_raw = cat.get("关键词集", "")
            if kw_set_raw:
                cat_keywords[cat_name].extend(
                    [kw.strip() for kw in kw_set_raw.split(",") if kw.strip()]
                )
        for kw in store.rows("keyword_lib"):
            if kw.get("status") == "已确认":
                cat_name = kw.get("所属类别", "")
                if cat_name in cat_keywords:
                    cat_keywords[cat_name].append(kw.get("关键词", ""))
        for cat_name, kw_list in cat_keywords.items():
            for kw_text in kw_list:
                add(cat_name, kw_text, "关键词库", cat_name)

        # 2. 独立人工标注：来自标注工具，与案例材料不同来源，撤回案例不影响它。
        for row in store.rows("label_tool"):
            if row.get("status") == "已确认":
                add(
                    row.get("标注类别", ""),
                    row.get("原始文本", ""),
                    SOURCE_LABEL,
                    row.get("登记编号", ""),
                )

        # 3. 复核回流样本
        for row in store.rows("human_review"):
            if row.get("status") == "已确认":
                corrected = row.get("人工判定", "")
                original_pred = row.get("原预测分类", "")
                reason = row.get("修正原因", "")
                if corrected and original_pred != corrected:
                    add(corrected, reason, SOURCE_REVIEW, row.get("登记编号", ""))

        # 4. 当前仍有效的相似案例（已撤回的不进入新预测）
        from app.services.similar_case import SimilarCaseService
        for label, text in SimilarCaseService().active_case_samples():
            ref_no = next(
                (c.get("登记编号", "") for c in store.rows("similar_case")
                 if c.get("status") == "已确认" and c.get("参考咨询", "") == text
                 and c.get("参考分类", "") == label),
                "",
            )
            add(label, text, SOURCE_CASE, ref_no)

        # 5. 凭据固定参考：取用瞬间冻结的分类与分值，案例撤回后仍可参与本次预测。
        for cred in pinned or []:
            snapshot = cred.get("snapshot", cred)
            add(
                snapshot.get("取用分类", ""),
                snapshot.get("参考咨询", ""),
                f"凭据固定-{snapshot.get('来源类型', SOURCE_CASE)}",
                cred.get("凭据编号", snapshot.get("来源登记编号", "")),
            )

        return examples, provenance

    def predict_intent(
        self,
        text: str,
        pinned_credentials: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """对咨询文本执行 TF-IDF 意图分类，返回预测分类、置信度分数、参考样本。"""
        text = text.strip()
        if len(text) < 2:
            return {"预测分类": None, "置信度分数": 0.0, "参考样本": None, "需人工复核": True}

        categories = [
            row for row in store.rows("category")
            if row.get("status") == "已确认" and row.get("启用状态") == "已启用"
        ]
        if not categories:
            return {"预测分类": None, "置信度分数": 0.0, "参考样本": None, "需人工复核": True}

        examples, provenance = self._build_examples(pinned_credentials)
        if not examples:
            return {"预测分类": None, "置信度分数": 0.0, "参考样本": None, "需人工复核": True}

        # TF-IDF 计算
        documents = [_tokenize(sample) for _, sample in examples]
        freq = Counter()
        for doc in documents:
            freq.update(doc)
        doc_count = len(documents)

        query_vec = _tfidf_vector(_tokenize(text), doc_count, freq)
        doc_vecs = [_tfidf_vector(doc, doc_count, freq) for doc in documents]

        scores: dict[str, tuple[float, str]] = {}
        for (label, sample), vec in zip(examples, doc_vecs):
            sim = _cosine_sim(query_vec, vec)
            if label not in scores or sim > scores[label][0]:
                scores[label] = (sim, sample)

        ranked = sorted(scores, key=lambda lbl: scores[lbl][0], reverse=True)
        if not ranked:
            return {"预测分类": None, "置信度分数": 0.0, "参考样本": None, "需人工复核": True}

        best_label = ranked[0]
        best_score, best_sample = scores[best_label]
        runner_up_score = scores[ranked[1]][0] if len(ranked) > 1 else 0.0

        # 从阈值配置读取判断标准
        min_conf = _get_threshold("min_confidence", 0.15)
        margin = _get_threshold("confidence_margin", 0.05)
        certain = best_score >= min_conf and best_score - runner_up_score >= margin

        # 实际采用来源：胜出样本的全部来历（案例材料与独立标注在此可并存、可区分）。
        adopted_sources = provenance.get((best_label, best_sample), [])
        source_summary = "、".join(
            f"{item['source_type']}:{item['来源登记编号']}" for item in adopted_sources
        )

        return {
            "预测分类": best_label if certain else f"{best_label}(低置信度)",
            "置信度分数": round(best_score, 4),
            "参考样本": best_sample,
            "需人工复核": not certain,
            "备选分类": ranked[1] if len(ranked) > 1 else None,
            "备选分数": round(runner_up_score, 4) if len(ranked) > 1 else 0.0,
            "参考来源": source_summary,
            "参考来源明细": adopted_sources,
        }

    def compute_model_stats(self) -> dict[str, Any]:
        """基于已确认的预测结果和人工复核计算模型统计数据。"""
        predictions = [
            row for row in store.rows("intent_predict")
            if row.get("status") == "已确认"
        ]
        reviews = [
            row for row in store.rows("human_review")
            if row.get("status") == "已确认"
        ]

        total = len(predictions)
        reviewed = len(reviews)
        correct = sum(
            1 for pred in predictions
            if any(
                rev.get("登记编号") == pred.get("登记编号") and
                rev.get("原预测分类") == rev.get("人工判定")
                for rev in reviews
            )
        )

        return {
            "total_predictions": total,
            "reviewed_count": reviewed,
            "correct_count": correct,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "review_ratio": round(reviewed / total, 4) if total else 0.0,
        }
