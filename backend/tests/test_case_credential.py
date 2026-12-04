"""案例取用凭据全链路测试：撤回前后证据稳定性、幂等重提与双入口溯源。"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def isolated_store():
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tf:
        db_path = tf.name
    os.environ["WORKBENCH_DB"] = db_path
    for mod in [k for k in list(sys.modules) if k.startswith("app")]:
        del sys.modules[mod]
    yield
    for path in (db_path, os.path.join(os.path.dirname(db_path), "triage.sqlite3")):
        try:
            os.unlink(path)
        except OSError:
            pass


def _seed_row(module: str, **fields):
    from app.store import store
    with store.edit(module):
        rows = store.rows(module)
        nid = max((int(r.get("id", 0)) for r in rows), default=0) + 1
        entry = {"id": nid, "pending": False, "abnormal": False}
        entry.update(fields)
        rows.append(entry)
    return nid


SAME_TEXT = "视频播放时画面一直卡顿没有声音"


def _prepare_corpus(with_label: bool = True, low_conf: bool = True):
    """搭出含类别、关键词、阈值、案例 C7 与同文独立标注的语料。"""
    _seed_row("category", 类别名称="播放体验", 关键词集="播放,视频,卡顿,缓冲,字幕",
              优先级="1", 启用状态="已启用", status="已确认", 登记编号="CATE-01",
              负责人="t", 生效版本="v1", 备注说明="")
    _seed_row("category", 类别名称="账户登录", 关键词集="登录,验证码,密码,账号",
              优先级="2", 启用状态="已启用", status="已确认", 登记编号="CATE-02",
              负责人="t", 生效版本="v1", 备注说明="")
    _seed_row("keyword_lib", 关键词="视频播放卡顿", 所属类别="播放体验", 匹配权重="1.0",
              status="已确认", 登记编号="KW-01", 添加日期="2026-11-29",
              负责人="t", 生效版本="v1", 备注说明="")
    _seed_row("keyword_lib", 关键词="登录收不到验证码", 所属类别="账户登录", 匹配权重="1.0",
              status="已确认", 登记编号="KW-02", 添加日期="2026-11-29",
              负责人="t", 生效版本="v1", 备注说明="")
    if low_conf:
        # 高阈值 + 大间隔：即便案例完全同文也强制走低置信人工复核路径。
        _seed_row("threshold", 参数名称="min_confidence", 当前阈值="1.50",
                  status="已确认", 生效时间="2026-11-29", 调整原因="test",
                  登记编号="TH-01", 负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("threshold", 参数名称="confidence_margin", 当前阈值="0.50",
                  status="已确认", 生效时间="2026-11-29", 调整原因="test",
                  登记编号="TH-02", 负责人="t", 生效版本="v1", 备注说明="")
    else:
        _seed_row("threshold", 参数名称="min_confidence", 当前阈值="0.02",
                  status="已确认", 生效时间="2026-11-29", 调整原因="test",
                  登记编号="TH-01", 负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("threshold", 参数名称="confidence_margin", 当前阈值="0.005",
                  status="已确认", 生效时间="2026-11-29", 调整原因="test",
                  登记编号="TH-02", 负责人="t", 生效版本="v1", 备注说明="")
    c7 = _seed_row(
        "similar_case", 参考咨询=SAME_TEXT, 参考分类="播放体验", 相似度分值="0.91",
        匹配日期="2026-11-30", 登记编号="SIMI-0007", 负责人="主管",
        生效版本="v1.0", 备注说明="案例 C7", status="已确认",
    )
    label_id = None
    if with_label:
        # 与 C7 同文的独立人工标注，来源不同于案例材料。
        label_id = _seed_row(
            "label_tool", 原始文本=SAME_TEXT, 标注类别="播放体验", 标注人员="标注员甲",
            标注日期="2026-11-30", 登记编号="LABE-0700", 负责人="标注员甲",
            生效版本="v1.0", 备注说明="独立人工标注", status="已确认",
        )
    return c7, label_id


class TestCaseCredentialLifecycle:

    def test_credential_freezes_snapshot_when_issued(self):
        from app.services.case_credential import CaseCredentialService
        from app.services.similar_case import SimilarCaseService
        c7, _ = _prepare_corpus()
        candidates = SimilarCaseService().find_similar(SAME_TEXT, top_k=5)
        assert candidates, "应能匹配到案例 C7"
        selected = next(c for c in candidates if c["source_id"] == c7)
        credential, msg = CaseCredentialService().issue_credential(
            selected, operator="客服A", request_token="tok-p12", inquiry_no="INQU-0012"
        )
        assert credential is not None
        assert credential["取用分类"] == "播放体验"
        assert credential["冻结相似度"] == selected["相似度分值"]
        assert credential["来源登记编号"] == "SIMI-0007"
        assert credential["snapshot"]["取用时间案例状态"] == "已确认"

    def test_withdrawn_case_cannot_be_selected_for_new_prediction(self):
        from app.services.case_credential import CaseCredentialService
        from app.services.similar_case import SimilarCaseService
        c7, _ = _prepare_corpus()
        SimilarCaseService().run_action(c7, "撤回记录")
        # 撤回后候选不再包含 C7
        candidates = SimilarCaseService().find_similar(SAME_TEXT, top_k=5)
        assert all(c["source_id"] != c7 for c in candidates)
        # 撤回后直接取用作凭据被拒绝
        case_ref = {"source_type": "相似案例", "source_id": c7, "相似度分值": "0.9"}
        credential, msg = CaseCredentialService().issue_credential(case_ref)
        assert credential is None
        assert "撤回" in msg

    def test_inquiry_with_selected_case_links_credential_prediction_review(self):
        from app.services.inquiry import InquiryService
        from app.store import store
        c7, _ = _prepare_corpus()
        svc = InquiryService()
        entry, missing, credential, notice = svc.create_entry_with_case(
            {"用户编号": "USR-12", "咨询内容": SAME_TEXT,
             "咨询渠道": "在线客服", "负责人": "客服A"},
            selected_case={"source_type": "相似案例", "source_id": c7, "相似度分值": "0.91"},
            request_token="tok-p12",
        )
        assert not missing and credential is not None
        assert entry["登记编号"] == f"INQU-{entry['id']:04d}"
        assert credential["关联咨询"] == entry["登记编号"]
        pred = store.find("intent_predict", credential["关联预测编号"])
        assert pred is not None and pred["关联凭据编号"] == credential["id"]
        # 低置信度自动复核并与凭据互相关联
        review = store.find("human_review", credential["关联复核编号"])
        assert review is not None and review["关联凭据编号"] == credential["id"]
        # 实际采用来源明细中能看到凭据固定参考
        sources = pred["参考来源明细"]
        assert any("凭据固定" in s["source_type"] for s in sources)

    def test_idempotent_resubmission_returns_same_inquiry_and_no_duplicate_review(self):
        from app.services.inquiry import InquiryService
        from app.store import store
        c7, _ = _prepare_corpus()
        svc = InquiryService()
        kwargs = dict(
            selected_case={"source_type": "相似案例", "source_id": c7, "相似度分值": "0.91"},
            request_token="tok-interrupt",
        )
        first, missing1, cred1, _ = svc.create_entry_with_case(
            {"用户编号": "USR-1", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"}, **kwargs
        )
        second, missing2, cred2, notice = svc.create_entry_with_case(
            {"用户编号": "USR-1", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"}, **kwargs
        )
        assert not missing1 and not missing2
        assert second["id"] == first["id"]
        assert cred2["id"] == cred1["id"]
        assert "沿用" in notice
        inquiries = [r for r in store.rows("inquiry") if r.get("幂等令牌") == "tok-interrupt"]
        reviews = [r for r in store.rows("human_review")
                   if r.get("关联咨询编号") == first["id"]]
        assert len(inquiries) == 1
        assert len(reviews) == 1

    def test_new_prediction_after_withdrawal_excludes_case_but_keeps_label(self):
        from app.services.inquiry import InquiryService
        from app.services.similar_case import SimilarCaseService
        from app.store import store
        c7, label_id = _prepare_corpus()
        # P12 先受理（预测仍在计算/复核中），凭据已发出
        svc = InquiryService()
        p12, _, cred12, _ = svc.create_entry_with_case(
            {"用户编号": "USR-12", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"},
            selected_case={"source_type": "相似案例", "source_id": c7, "相似度分值": "0.91"},
            request_token="tok-p12",
        )
        SimilarCaseService().run_action(c7, "撤回记录")
        # P13 同文新咨询，不再带 C7
        p13, _, cred13, _ = svc.create_entry_with_case(
            {"用户编号": "USR-13", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"},
            request_token="tok-p13",
        )
        assert cred13 is None
        pred13 = next(
            r for r in store.rows("intent_predict")
            if r.get("关联咨询编号") == p13["id"]
        )
        refs = pred13["参考来源明细"]
        # 撤回案例不作为新预测来源
        assert all("SIMI-0007" not in s["来源登记编号"] for s in refs)
        # 同文独立标注仍参与打分
        assert any(s["来源登记编号"] == "LABE-0700" for s in refs)
        # P12 的已冻结预测记录仍保留凭据固定参考，结论未被重写
        pred12 = next(
            r for r in store.rows("intent_predict")
            if r.get("关联咨询编号") == p12["id"]
        )
        assert any("凭据固定" in s["source_type"] for s in pred12["参考来源明细"])
        stored_cred = store.find("case_credential", cred12["id"])
        assert stored_cred["取用分类"] == "播放体验"
        assert stored_cred["冻结相似度"] == "0.91"

    def test_confirmed_inquiry_conclusion_not_rewritten_by_case_withdrawal(self):
        from app.services.human_review import HumanReviewService
        from app.services.inquiry import InquiryService
        from app.services.intent_predict import IntentPredictService
        from app.services.similar_case import SimilarCaseService
        from app.store import store
        c7, _ = _prepare_corpus(low_conf=False)
        svc = InquiryService()
        inquiry, _, credential, _ = svc.create_entry_with_case(
            {"用户编号": "USR-9", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"},
            selected_case={"source_type": "相似案例", "source_id": c7, "相似度分值": "0.91"},
            request_token="tok-done",
        )
        pred_pk = credential["关联预测编号"]
        IntentPredictService().run_action(pred_pk, "确认预测")
        stored = store.find("case_credential", credential["id"])
        assert stored["status"] == "已确认"
        SimilarCaseService().run_action(c7, "撤回记录")
        # 已办完：预测与凭据均未被撤回动作改写
        assert store.find("intent_predict", pred_pk)["status"] == "已确认"
        assert store.find("case_credential", credential["id"])["status"] == "已确认"
        assert store.find("case_credential", credential["id"])["冻结相似度"] == "0.91"
        # 复核服务对已确认复核的重提也保持幂等（无复核时该路径安全跳过）
        review_pk = credential.get("关联复核编号")
        if review_pk:
            entry, msg = HumanReviewService().run_action(review_pk, "提交复核")
            assert entry["status"] == "已确认"

    def test_review_resubmit_is_idempotent_and_bundle_traceable(self):
        from app.services.case_credential import CaseCredentialService
        from app.services.human_review import HumanReviewService
        from app.services.inquiry import InquiryService
        from app.store import store
        c7, _ = _prepare_corpus()
        svc = InquiryService()
        inquiry, _, credential, _ = svc.create_entry_with_case(
            {"用户编号": "USR-5", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"},
            selected_case={"source_type": "相似案例", "source_id": c7, "相似度分值": "0.91"},
            request_token="tok-rev",
        )
        review_pk = credential["关联复核编号"]
        review = store.find("human_review", review_pk)
        review["人工判定"] = "播放体验"
        HumanReviewService().run_action(review_pk, "提交复核")
        # 页面中断后重提同一次确认：不重复发起复核
        entry, msg = HumanReviewService().run_action(review_pk, "提交复核")
        assert "沿用" in msg
        reviews = [r for r in store.rows("human_review")
                   if r.get("关联咨询编号") == inquiry["id"]]
        assert len(reviews) == 1
        # 凭据入口查出最初选择与实际采用来源
        bundle = CaseCredentialService().review_bundle(credential["id"])
        assert bundle["最初选择"]["来源登记编号"] == "SIMI-0007"
        assert bundle["review"]["id"] == review_pk
        assert bundle["实际采用来源"]
        # 复核入口反查得到同一套证据
        bundle2 = CaseCredentialService().review_bundle_for_review(review_pk)
        assert bundle2["credential"]["id"] == credential["id"]
        assert bundle2["最初选择"] == bundle["最初选择"]

    def test_bundle_flags_withdrawn_case_and_independent_label(self):
        from app.services.case_credential import CaseCredentialService
        from app.services.inquiry import InquiryService
        from app.services.similar_case import SimilarCaseService
        c7, label_id = _prepare_corpus()
        svc = InquiryService()
        _, _, credential, _ = svc.create_entry_with_case(
            {"用户编号": "USR-6", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"},
            selected_case={"source_type": "相似案例", "source_id": c7, "相似度分值": "0.91"},
            request_token="tok-flag",
        )
        SimilarCaseService().run_action(c7, "撤回记录")
        bundle = CaseCredentialService().review_bundle(credential["id"])
        assert bundle["案例已撤回"] is True
        assert bundle["案例当前状态"] == "已撤回"
        # 同文独立标注来自不同来源，仍可在回执中核对
        assert any(r["id"] == label_id for r in bundle["同文独立标注"])
        # 凭据冻结内容不受刷新/撤回影响
        assert bundle["credential"]["冻结相似度"] == "0.91"

    def test_recheck_candidates_keeps_original_evidence_for_pending_inquiry(self):
        from app.services.case_credential import CaseCredentialService
        from app.services.inquiry import InquiryService
        from app.services.similar_case import SimilarCaseService
        c7, _ = _prepare_corpus()
        svc = InquiryService()
        inquiry, _, credential, _ = svc.create_entry_with_case(
            {"用户编号": "USR-7", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"},
            selected_case={"source_type": "相似案例", "source_id": c7, "相似度分值": "0.91"},
            request_token="tok-recheck",
        )
        SimilarCaseService().run_action(c7, "撤回记录")
        bundle = CaseCredentialService().recheck_candidates(inquiry["id"])
        assert bundle["原案例已撤回"] is True
        assert "重新核对" in bundle["提示"]
        assert bundle["credential"]["id"] == credential["id"]
        assert bundle["最初选择"]["来源登记编号"] == "SIMI-0007"
        # 最新候选不再含撤回案例
        assert all(c["source_id"] != c7 for c in bundle["最新候选"])

    def test_match_order_is_stable_across_refreshes(self):
        from app.services.similar_case import SimilarCaseService
        _prepare_corpus(with_label=False)
        svc = SimilarCaseService()
        first = svc.find_similar(SAME_TEXT, top_k=5)
        second = svc.find_similar(SAME_TEXT, top_k=5)
        assert [(c["source_type"], c["source_id"]) for c in first] == \
               [(c["source_type"], c["source_id"]) for c in second]

    def test_withdrawal_between_selection_and_submission_keeps_inquiry_without_case(self):
        """客服选中 C7 后、提交登记前主管撤回：咨询照常受理，但不引用已撤回案例。"""
        from app.services.inquiry import InquiryService
        from app.services.similar_case import SimilarCaseService
        from app.store import store
        c7, label_id = _prepare_corpus()
        SimilarCaseService().run_action(c7, "撤回记录")
        svc = InquiryService()
        entry, missing, credential, _ = svc.create_entry_with_case(
            {"用户编号": "USR-8", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"},
            selected_case={"source_type": "相似案例", "source_id": c7, "相似度分值": "0.91"},
            request_token="tok-race",
        )
        assert not missing and entry is not None
        assert credential is None
        assert "撤回" in entry["备注说明"]
        pred = next(
            r for r in store.rows("intent_predict")
            if r.get("关联咨询编号") == entry["id"]
        )
        assert all("SIMI-0007" not in s["来源登记编号"]
                   for s in pred["参考来源明细"])
        # 同文独立标注不受案例撤回影响，仍参与本次打分
        assert any(s["来源登记编号"] == "LABE-0700"
                   for s in pred["参考来源明细"])

    def test_separate_label_and_case_sources_both_appear_in_provenance(self):
        """案例材料与同文独立标注来自不同来源，回执中两者可分别核对。"""
        from app.services.inquiry import InquiryService
        from app.store import store
        c7, label_id = _prepare_corpus(low_conf=False)
        svc = InquiryService()
        _, _, credential, _ = svc.create_entry_with_case(
            {"用户编号": "USR-4", "咨询内容": SAME_TEXT, "咨询渠道": "在线客服"},
            selected_case={"source_type": "相似案例", "source_id": c7, "相似度分值": "0.91"},
            request_token="tok-src",
        )
        pred = store.find("intent_predict", credential["关联预测编号"])
        source_types = {s["source_type"] for s in pred["参考来源明细"]}
        assert "人工标注" in source_types
        assert any("凭据固定" in t for t in source_types)
        # 列表字段保留人类可读的来源摘要，刷新前后可对账
        assert "人工标注:LABE-0700" in pred["参考来源"]
