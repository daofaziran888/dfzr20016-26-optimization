"""案例取用凭据领域服务。

客服从匹配案例中选中的确切参考记录在取用瞬间固化为凭据：当时的分类、
相似度分值、来源登记编号与案例状态全部冻结在凭据内。之后案例被主管撤回、
页面刷新或候选列表重算，都不会改写已发出的凭据，登记咨询与人工复核可以
凭凭据编号核对真实出处。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.base import BaseModuleService
from app.store import store

SOURCE_INQUIRY = "咨询记录"
SOURCE_CASE = "相似案例"
SOURCE_LABEL = "人工标注"
SOURCE_REVIEW = "复核回流"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


class CaseCredentialService(BaseModuleService):
    MODULE = "case_credential"
    ENTITY = "案例取用凭据"
    OPERATION_TERM = "取用案例"
    ACTION_HOLD = None
    LIST_FIELDS = [
        "凭据编号", "案例编号", "来源类型", "参考咨询", "取用分类",
        "冻结相似度", "冻结匹配日期", "关联咨询", "关联预测",
        "来源登记编号", "取用时间", "登记编号", "负责人", "生效版本", "备注说明",
    ]
    REQUIRED_FIELDS = ["案例编号", "来源类型", "参考咨询", "取用分类", "冻结相似度"]
    STATUS_ORDER = ["草稿", "已受理", "已确认", "已撤回"]
    ACTION_RULES = {"取用案例": "已受理", "凭据确认": "已确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    # ------------------------------------------------------------------ 登记
    def find_by_token(self, request_token: str) -> dict[str, Any] | None:
        """按幂等令牌找回已发出的凭据，供页面中断后的重提请求沿用。"""
        if not request_token:
            return None
        return next(
            (row for row in store.rows(self.MODULE) if row.get("幂等令牌") == request_token),
            None,
        )

    def issue_credential(
        self,
        case_ref: dict[str, Any],
        *,
        operator: str = "",
        request_token: str = "",
        inquiry_no: str = "",
    ) -> tuple[dict[str, Any] | None, str]:
        """按客服选中的确切参考记录发出取用凭据。

        case_ref 至少包含 source_type、source_id，其余快照字段可由调用方
        （相似案例服务）直接给出。凭据内容在取用瞬间冻结，后续不再随案例变化。
        """
        if request_token:
            existing = self.find_by_token(request_token)
            if existing is not None:
                return existing, "凭据已存在，沿用已登记来源"

        source_type = case_ref.get("source_type", "")
        source_id = case_ref.get("source_id")
        live: dict[str, Any] | None = None
        if source_type == SOURCE_CASE and source_id is not None:
            live = store.find("similar_case", int(source_id))
        elif source_type == SOURCE_INQUIRY and source_id is not None:
            live = store.find("inquiry", int(source_id))
        if live is None:
            return None, "选中的参考记录不存在或已归档"

        # 撤回之后受理的新预测不允许再引用该案例；撤回前已经受理的凭据不受影响。
        if live.get("status") == "已撤回":
            return None, "参考案例已撤回，不能作为新预测的取用来源"

        snapshot = self._snapshot(source_type, live, case_ref)
        with store.edit(self.MODULE):
            rows = store.rows(self.MODULE)
            cred_id = max((int(row.get("id", 0)) for row in rows), default=0) + 1
            cred_no = f"CRED-{cred_id:04d}"
            entry = {
                "id": cred_id,
                "凭据编号": cred_no,
                "案例编号": snapshot["案例编号"],
                "来源类型": source_type,
                "参考咨询": snapshot["参考咨询"],
                "取用分类": snapshot["取用分类"],
                "冻结相似度": snapshot["冻结相似度"],
                "冻结匹配日期": snapshot["冻结匹配日期"],
                "关联咨询": inquiry_no,
                "关联预测": "",
                "来源登记编号": snapshot["来源登记编号"],
                "取用时间": _now(),
                "登记编号": cred_no,
                "负责人": operator or live.get("负责人", "系统"),
                "生效版本": "v1.0",
                "备注说明": f"取用{source_type} {snapshot['案例编号']}，冻结出处与分值",
                "status": "已受理",
                "pending": True,
                "abnormal": False,
                # 结构化快照与内部关联字段不进入通用清单/导出列，只服务溯源接口。
                "snapshot": snapshot,
                "幂等令牌": request_token,
                "案例状态": live.get("status", ""),
                "关联咨询编号": case_ref.get("inquiry_pk"),
                "关联预测编号": None,
                "关联复核编号": None,
            }
            rows.append(entry)
        return entry, "案例取用凭据已登记"

    @staticmethod
    def _snapshot(source_type: str, live: dict[str, Any], case_ref: dict[str, Any]) -> dict[str, Any]:
        """从当前案例记录构造不可变快照；候选接口已算出的分值优先采用。"""
        if source_type == SOURCE_CASE:
            ref_no = live.get("登记编号", "")
            content = live.get("参考咨询", "")
            category = live.get("参考分类", "")
            matched_on = live.get("匹配日期", "")
        else:
            ref_no = live.get("登记编号", "")
            content = live.get("咨询内容", "")
            category = live.get("登记编号", "")
            matched_on = live.get("登记时间", "")
        score = case_ref.get("相似度分值")
        if score is None:
            score = live.get("相似度分值", "0")
        return {
            "案例编号": ref_no,
            "来源类型": source_type,
            "来源登记编号": ref_no,
            "参考咨询": content,
            "取用分类": category,
            "冻结相似度": str(score),
            "冻结匹配日期": matched_on,
            "取用时间案例状态": live.get("status", ""),
        }

    # ------------------------------------------------------------------ 关联
    def attach_inquiry(
        self,
        credential_id: int,
        *,
        inquiry_no: str,
        inquiry_pk: int | None,
        prediction_no: str = "",
        prediction_pk: int | None = None,
        review_no: str = "",
        review_pk: int | None = None,
    ) -> None:
        """把登记咨询、预测与复核编号回填到凭据，形成完整出处链路。"""
        with store.edit(self.MODULE):
            entry = store.find(self.MODULE, credential_id)
            if entry is None:
                return
            if inquiry_no:
                entry["关联咨询"] = inquiry_no
                entry["关联咨询编号"] = inquiry_pk
            if prediction_no:
                entry["关联预测"] = prediction_no
                entry["关联预测编号"] = prediction_pk
            if review_no:
                entry["关联复核编号"] = review_pk
                entry["备注说明"] = f'{entry.get("备注说明", "")} | 低置信复核 {review_no}'.strip(" |")
    def mark_confirmed(self, credential_id: int) -> None:
        """咨询办完（预测确认或复核提交）后封存凭据，结论不再受案例去向影响。"""
        with store.edit(self.MODULE):
            entry = store.find(self.MODULE, credential_id)
            if entry is None or entry.get("status") == "已撤回":
                return
            entry["status"] = "已确认"
            entry["pending"] = False

    def mark_confirmed_for_inquiry(self, inquiry_no: str) -> None:
        if not inquiry_no:
            return
        with store.edit(self.MODULE):
            for row in store.rows(self.MODULE):
                if row.get("关联咨询") == inquiry_no and row.get("status") != "已撤回":
                    row["status"] = "已确认"
                    row["pending"] = False

    # ------------------------------------------------------------------ 溯源
    def _live_case(self, credential: dict[str, Any]) -> dict[str, Any] | None:
        source_type = credential.get("来源类型")
        ref_no = credential.get("来源登记编号", "")
        module = "similar_case" if source_type == SOURCE_CASE else "inquiry"
        return next(
            (row for row in store.rows(module) if row.get("登记编号") == ref_no),
            None,
        )

    def review_bundle(self, credential_id: int) -> dict[str, Any] | None:
        """凭凭据打开低置信复核：还原最初选择、实际采用来源与案例当前状态。"""
        credential = store.find(self.MODULE, credential_id)
        if credential is None:
            return None
        inquiry_pk = credential.get("关联咨询编号")
        inquiry = store.find("inquiry", inquiry_pk) if inquiry_pk else None
        prediction_pk = credential.get("关联预测编号")
        prediction = (
            store.find("intent_predict", prediction_pk) if prediction_pk else None
        )
        review_pk = credential.get("关联复核编号")
        review = store.find("human_review", review_pk) if review_pk else None
        live_case = self._live_case(credential)
        same_text = [
            row
            for row in store.rows("label_tool")
            if row.get("status") == "已确认"
            and row.get("原始文本") == credential.get("参考咨询")
            and "复核回流" not in str(row.get("备注说明", ""))
        ]
        unfinished = bool(
            inquiry is None
            or inquiry.get("status") not in ("已确认", "已撤回")
            or (prediction is not None and prediction.get("pending"))
        )
        return {
            "credential": credential,
            "inquiry": inquiry,
            "prediction": prediction,
            "review": review,
            "最初选择": credential.get("snapshot", {}),
            "实际采用来源": (prediction or {}).get("参考来源明细", []),
            "案例当前状态": (live_case or {}).get("status", "已归档"),
            "案例已撤回": (live_case or {}).get("status") == "已撤回" or live_case is None,
            "同文独立标注": same_text,
            "可继续处理": unfinished,
        }

    def review_bundle_for_review(self, review_id: int) -> dict[str, Any] | None:
        """复核入口：经复核记录反查凭据，再还原同一套证据来历。"""
        review = store.find("human_review", review_id)
        if review is None:
            return None
        cred_id = review.get("关联凭据编号")
        if cred_id is None:
            ref = review.get("关联凭据", "")
            cred_id = next(
                (row["id"] for row in store.rows(self.MODULE) if row.get("凭据编号") == ref),
                None,
            )
        if cred_id is None:
            return {
                "credential": None,
                "inquiry": None,
                "prediction": None,
                "review": review,
                "最初选择": {},
                "实际采用来源": [],
                "案例当前状态": "无凭据",
                "案例已撤回": False,
                "同文独立标注": [],
                "可继续处理": review.get("status") != "已确认",
            }
        return self.review_bundle(int(cred_id))

    def recheck_candidates(self, inquiry_id: int) -> dict[str, Any] | None:
        """未办完的咨询重新核对候选：保留原证据，同时给出去撤回后的最新候选。"""
        from app.services.similar_case import SimilarCaseService

        inquiry = store.find("inquiry", inquiry_id)
        if inquiry is None:
            return None
        text = inquiry.get("咨询内容", "")
        credentials = [
            row for row in store.rows(self.MODULE)
            if row.get("关联咨询编号") == inquiry_id
        ]
        credential = credentials[-1] if credentials else None
        live_case = self._live_case(credential) if credential else None
        candidates = SimilarCaseService().find_similar(text, top_k=5)
        return {
            "inquiry": inquiry,
            "credential": credential,
            "最初选择": (credential or {}).get("snapshot", {}),
            "原案例当前状态": (live_case or {}).get("status", "已归档"),
            "原案例已撤回": live_case is None
            or (live_case or {}).get("status") == "已撤回",
            "最新候选": candidates,
            "提示": "原参考案例已撤回，请重新核对候选"
            if live_case is None or live_case.get("status") == "已撤回"
            else "原参考案例仍可用，可继续处理",
        }
