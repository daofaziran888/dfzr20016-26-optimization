"""相似案例领域服务：基于 TF-IDF 相似度查找历史案例，辅助客服判断分类参考。"""
from __future__ import annotations

from collections import Counter
from math import log, sqrt
import re
from typing import Any

from app.services.base import BaseModuleService
from app.services.case_credential import SOURCE_CASE, SOURCE_INQUIRY
from app.store import store


def _sim_tokenize(text: str) -> Counter:
    chunks = re.findall(r"[㐀-鿿]+|[a-z0-9]+", text.lower())
    tokens: Counter = Counter()
    for chunk in chunks:
        if chunk.isascii() or len(chunk) == 1:
            tokens[chunk] += 1
        else:
            for i in range(len(chunk) - 1):
                tokens[chunk[i : i + 2]] += 1
    return tokens


def _sim_score(a: str, b: str) -> float:
    """计算两段文本的 TF-IDF 余弦相似度。"""
    ta = _sim_tokenize(a)
    tb = _sim_tokenize(b)
    # Document frequency: how many docs each term appears in
    df = Counter()
    for term in set(ta):
        df[term] += 1
    for term in set(tb):
        df[term] += 1
    n = 2
    idf = {t: log((n + 1) / max(c, 1)) for t, c in df.items()}
    va = {t: (1 + log(c)) * idf[t] for t, c in ta.items()}
    vb = {t: (1 + log(c)) * idf[t] for t, c in tb.items()}
    dot = sum(v * vb.get(t, 0) for t, v in va.items())
    na = sqrt(sum(v * v for v in va.values()))
    nb = sqrt(sum(v * v for v in vb.values()))
    return dot / (na * nb) if na and nb else 0.0


class SimilarCaseService(BaseModuleService):
    MODULE = "similar_case"
    ENTITY = "历史案例"
    OPERATION_TERM = "匹配案例"
    ACTION_HOLD = None
    LIST_FIELDS = ["参考咨询", "参考分类", "相似度分值", "匹配日期", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["参考咨询", "参考分类", "相似度分值"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"匹配案例": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def find_similar(self, inquiry_text: str, top_k: int = 5) -> list[dict[str, Any]]:
        """查找与咨询文本最相似的已确认历史案例。

        撤回后的案例不再出现在候选中（撤回后受理的新预测不引用它）；
        排序固定为相似度降序、来源与登记编号升序，刷新前后结果稳定。
        每条候选都带 source_type/source_id，可直接交给凭据服务固化出处。
        """
        confirmed_inquiries = [
            row for row in store.rows("inquiry")
            if row.get("status") == "已确认"
        ]
        confirmed_cases = [
            row for row in store.rows(self.MODULE)
            if row.get("status") == "已确认"
        ]

        scored: list[tuple[float, str, str, dict[str, Any]]] = []
        for inq in confirmed_inquiries:
            content = inq.get("咨询内容", "")
            if content:
                sim = _sim_score(inquiry_text, content)
                if sim > 0.1:
                    ref_no = inq.get("登记编号", "")
                    scored.append((sim, SOURCE_INQUIRY, ref_no, {
                        "source_type": SOURCE_INQUIRY,
                        "source_id": inq.get("id"),
                        "案例编号": ref_no,
                        "来源登记编号": ref_no,
                        "参考咨询": content,
                        "参考分类": ref_no,
                        "相似度分值": str(round(sim, 4)),
                        "匹配日期": inq.get("登记时间", ""),
                        "登记编号": ref_no,
                    }))
        for case in confirmed_cases:
            ref = case.get("参考咨询", "")
            if ref:
                sim = _sim_score(inquiry_text, ref)
                if sim > 0.1:
                    ref_no = case.get("登记编号", "")
                    scored.append((sim, SOURCE_CASE, ref_no, {
                        **case,
                        "source_type": SOURCE_CASE,
                        "source_id": case.get("id"),
                        "案例编号": ref_no,
                        "来源登记编号": ref_no,
                        "相似度分值": str(round(sim, 4)),
                    }))

        # 稳定次序：相似度降序，同分时来源类型、登记编号固定升序，刷新不抖动。
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        return [item for _, _, _, item in scored[:top_k]]

    def active_case_samples(self) -> list[tuple[str, str]]:
        """供意图预测使用的活跃案例样本（label, 参考咨询）。

        已撤回案例不进入新预测的训练语料；已发出凭据的固定参考由凭据
        服务单独提供，因此这里只看当前仍为已确认的记录。
        """
        samples: list[tuple[str, str]] = []
        for case in store.rows(self.MODULE):
            if case.get("status") != "已确认":
                continue
            label = case.get("参考分类", "")
            text = case.get("参考咨询", "")
            if label and text:
                samples.append((label, text))
        return samples

    def resolve_selection(self, source_type: str, source_id: int) -> dict[str, Any] | None:
        """把客服选中的候选还原为带实时分值校验的取用入参。"""
        module = "similar_case" if source_type == SOURCE_CASE else "inquiry"
        live = store.find(module, source_id)
        if live is None or live.get("status") != "已确认":
            return None
        if source_type == SOURCE_CASE:
            return {
                "source_type": SOURCE_CASE,
                "source_id": live.get("id"),
                "相似度分值": live.get("相似度分值", "0"),
            }
        return {
            "source_type": SOURCE_INQUIRY,
            "source_id": live.get("id"),
            "相似度分值": "1.0",
        }
