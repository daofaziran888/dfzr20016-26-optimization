"""案例取用与证据溯源接口。

覆盖「匹配案例 → 选中参考 → 登记咨询/预测 → 低置信复核」全链路的出处管理：
- 候选匹配只返回未撤回案例，刷新前后排序稳定；
- 选中记录在取用瞬间冻结为凭据，撤回案例不影响已受理凭据；
- 复核与重新核对两个入口都能凭凭据还原最初选择与实际采用来源。
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.case_credential import CaseCredentialService
from app.services.similar_case import SimilarCaseService

router = APIRouter(prefix="/api/feature", tags=["案例证据溯源"])


class MatchQuery(BaseModel):
    text: str
    top_k: int = 5


class Selection(BaseModel):
    source_type: str
    source_id: int
    相似度分值: str | None = None
    负责人: str = ""
    幂等令牌: str = ""
    关联咨询: str = ""


@router.post("/similar-cases/match")
def match_similar_cases(query: MatchQuery) -> dict[str, Any]:
    """按咨询文本匹配候选案例，撤回案例不参与，结果带稳定来源标识。"""
    text = query.text.strip()
    if len(text) < 2:
        raise HTTPException(422, "请至少输入两个字符")
    items = SimilarCaseService().find_similar(text, top_k=query.top_k)
    return {"items": items, "total": len(items)}


@router.post("/case-credentials")
def issue_credential(selection: Selection) -> dict[str, Any]:
    """客服选中确切参考记录后登记案例取用凭据，冻结当时分类与匹配分数。"""
    case_ref = SimilarCaseService().resolve_selection(
        selection.source_type, selection.source_id
    )
    if case_ref is None:
        raise HTTPException(404, "选中的参考记录不存在或已撤回")
    if selection.相似度分值:
        case_ref["相似度分值"] = selection.相似度分值
    credential, message = CaseCredentialService().issue_credential(
        case_ref,
        operator=selection.负责人,
        request_token=selection.幂等令牌,
        inquiry_no=selection.关联咨询,
    )
    if credential is None:
        raise HTTPException(409, message)
    return {"ok": True, "message": message, "credential": credential}


@router.get("/reviews/by-credential/{credential_id}")
def review_by_credential(credential_id: int) -> dict[str, Any]:
    """凭据入口：打开已受理咨询的低置信复核，查出最初选择和实际采用来源。"""
    bundle = CaseCredentialService().review_bundle(credential_id)
    if bundle is None:
        raise HTTPException(404, "案例取用凭据不存在")
    return bundle


@router.get("/reviews/{review_id}/evidence")
def review_evidence(review_id: int) -> dict[str, Any]:
    """复核入口：经复核记录反查凭据，两个入口保留同一套证据来历。"""
    bundle = CaseCredentialService().review_bundle_for_review(review_id)
    if bundle is None:
        raise HTTPException(404, "复核记录不存在")
    return bundle


@router.get("/inquiries/{inquiry_id}/recheck-candidates")
def recheck_candidates(inquiry_id: int) -> dict[str, Any]:
    """未完成判断的旧咨询重新核对候选，并保留原证据来历。"""
    bundle = CaseCredentialService().recheck_candidates(inquiry_id)
    if bundle is None:
        raise HTTPException(404, "咨询记录不存在")
    return bundle
