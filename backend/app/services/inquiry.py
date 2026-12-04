"""咨询登记领域服务：受理客服咨询，自动触发意图预测，启动全链路处理。"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.base import BaseModuleService
from app.store import store


class InquiryService(BaseModuleService):
    MODULE = "inquiry"
    ENTITY = "咨询记录"
    OPERATION_TERM = "登记咨询"
    ACTION_HOLD = None
    LIST_FIELDS = ["用户编号", "咨询内容", "咨询渠道", "登记时间", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["用户编号", "咨询内容", "咨询渠道"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"登记咨询": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def create_entry(
        self,
        values: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """通用登记入口（保持基类两元组契约），不带案例凭据，登记后自动预测。"""
        entry, missing, _credential, _notice = self.create_entry_with_case(values)
        return entry, missing

    def create_entry_with_case(
        self,
        values: dict[str, Any],
        *,
        selected_case: dict[str, Any] | None = None,
        request_token: str = "",
    ) -> tuple[dict[str, Any] | None, list[str], dict[str, Any] | None, str]:
        """登记咨询并自动预测。

        selected_case 为客服从匹配案例中选中的确切参考记录（含 source_type、
        source_id）；request_token 用于页面中断重提时的幂等控制：同一令牌
        直接返回已登记咨询及其凭据，不重复登记、不重复发起人工复核。
        """
        request_token = str(request_token or "").strip()
        if request_token:
            existing = next(
                (row for row in store.rows(self.MODULE) if row.get("幂等令牌") == request_token),
                None,
            )
            if existing is not None:
                from app.services.case_credential import CaseCredentialService
                cred = CaseCredentialService().find_by_token(request_token)
                return existing, [], cred, "请求已登记，沿用原咨询与来源"

        with store.edit(self.MODULE):
            entry, missing = self._create_entry_core(values, request_token)
        if not (entry and not missing):
            return entry, missing, None, ""

        credential = None
        if selected_case:
            from app.services.case_credential import CaseCredentialService
            credential, cred_msg = CaseCredentialService().issue_credential(
                selected_case,
                operator=str(entry.get("负责人", "")),
                request_token=request_token,
                inquiry_no=entry.get("登记编号", ""),
            )
            if credential is None:
                # 案例在选择与提交之间被撤回：登记不阻断，但不引用该案例。
                with store.edit(self.MODULE):
                    persisted = store.find(self.MODULE, entry["id"])
                    note = f'{persisted.get("备注说明", "")} | {cred_msg}'.strip(" |")
                    persisted["备注说明"] = note
                    entry["备注说明"] = note
            else:
                # 后续编辑会重新解码 JSON，需回到仓库读取最新凭据对象。
                credential = store.find("case_credential", credential["id"])
        self._auto_predict(entry, credential)
        if credential:
            credential = store.find("case_credential", credential["id"])
        return entry, [], credential, ""

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        return self._create_entry_core(values)

    def _create_entry_core(
        self,
        values: dict[str, Any],
        request_token: str = "",
    ) -> tuple[dict[str, Any] | None, list[str]]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing
        rows = store.rows(self.MODULE)
        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["登记时间"] = entry.get("登记时间") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        entry["登记编号"] = entry.get("登记编号") or f"INQU-{entry['id']:04d}"
        entry["status"] = self.STATUS_ORDER[0]
        entry["pending"] = True
        entry["abnormal"] = False
        entry["幂等令牌"] = request_token
        rows.append(entry)
        return entry, []

    def _auto_predict(
        self,
        inquiry: dict[str, Any],
        credential: dict[str, Any] | None = None,
    ) -> None:
        """登记咨询后自动进行意图预测。在 edit 上下文外调用，可以安全修改其他模块。"""
        from app.services.intent_predict import IntentPredictService
        text = inquiry.get("咨询内容", "")
        if not text:
            return
        predictor = IntentPredictService()
        result = predictor.predict_intent(
            text, pinned_credentials=[credential] if credential else None
        )
        pred_text = result.get("预测分类", "未分类")
        pred_score = result.get("置信度分数", 0)
        needs_review = result.get("需人工复核", False)

        # 创建意图预测记录
        with store.edit("intent_predict"):
            pred_rows = store.rows("intent_predict")
            pred_id = max((int(row.get("id", 0)) for row in pred_rows), default=0) + 1
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            pred_no = f"INTE-{pred_id:04d}"
            pred_rows.append({
                "id": pred_id,
                "原始咨询": text,
                "预测分类": str(pred_text),
                "置信度分数": str(pred_score),
                "预测时间": now,
                "登记编号": pred_no,
                "负责人": inquiry.get("负责人", ""),
                "生效版本": "v1.0",
                "备注说明": f"自动触发预测 咨询{inquiry['登记编号']}"
                + (" | 需人工复核" if needs_review else ""),
                "参考来源": result.get("参考来源", ""),
                # 实际采用来源明细随预测冻结，案例后续撤回不影响本记录。
                "参考来源明细": result.get("参考来源明细", []),
                "关联咨询": inquiry.get("登记编号", ""),
                "关联咨询编号": inquiry.get("id"),
                "关联凭据编号": credential.get("id") if credential else None,
                "status": "草稿",
                "pending": True,
                "abnormal": needs_review,
            })

        # 低置信度自动创建人工复核记录；同一咨询已有复核时不重复发起。
        if needs_review:
            with store.edit("human_review"):
                review_rows = store.rows("human_review")
                dup = next(
                    (r for r in review_rows
                     if r.get("关联咨询编号") == inquiry.get("id")
                     and r.get("status") in ("草稿", "待确认", "已确认")),
                    None,
                )
                if dup is None:
                    rev_id = max((int(row.get("id", 0)) for row in review_rows), default=0) + 1
                    review_no = f"HUMA-{rev_id:04d}"
                    review_rows.append({
                        "id": rev_id,
                        "原预测分类": str(pred_text),
                        "人工判定": "",
                        "修正原因": "低置信度自动转复核",
                        "复核人": "",
                        "登记编号": review_no,
                        "负责人": inquiry.get("负责人", ""),
                        "生效版本": "v1.0",
                        "备注说明": f"咨询{inquiry['登记编号']}预测置信度不足，需人工复核",
                        "关联咨询": inquiry.get("登记编号", ""),
                        "关联咨询编号": inquiry.get("id"),
                        "关联预测": pred_no,
                        "关联凭据": credential.get("凭据编号", "") if credential else "",
                        "关联凭据编号": credential.get("id") if credential else None,
                        "status": "草稿",
                        "pending": True,
                        "abnormal": False,
                    })
                else:
                    review_no = dup.get("登记编号", "")
                    rev_id = dup.get("id")
            if credential:
                from app.services.case_credential import CaseCredentialService
                CaseCredentialService().attach_inquiry(
                    credential["id"],
                    inquiry_no=inquiry.get("登记编号", ""),
                    inquiry_pk=inquiry.get("id"),
                    prediction_no=pred_no,
                    prediction_pk=pred_id,
                    review_no=review_no,
                    review_pk=rev_id,
                )
            return

        if credential:
            from app.services.case_credential import CaseCredentialService
            CaseCredentialService().attach_inquiry(
                credential["id"],
                inquiry_no=inquiry.get("登记编号", ""),
                inquiry_pk=inquiry.get("id"),
                prediction_no=pred_no,
                prediction_pk=pred_id,
            )
