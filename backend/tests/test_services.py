"""Tests for intent classification pipeline: inquiry -> intent_predict -> human_review -> feedback loop."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest


@pytest.fixture(autouse=True)
def isolated_store():
    """Use a temporary sqlite database, reimport app modules."""
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tf:
        db_path = tf.name
    os.environ["WORKBENCH_DB"] = db_path
    for mod in [k for k in list(sys.modules) if k.startswith("app")]:
        del sys.modules[mod]
    yield
    try:
        os.unlink(db_path)
    except OSError:
        pass
    triage = os.path.join(os.path.dirname(db_path), "triage.sqlite3")
    try:
        os.unlink(triage)
    except OSError:
        pass


def _seed_row(module: str, **fields):
    """Append a row to a module, persisting via edit context."""
    from app.store import store
    with store.edit(module):
        rows = store.rows(module)
        nid = max((int(r.get("id", 0)) for r in rows), default=0) + 1
        entry = {"id": nid, "pending": False, "abnormal": False}
        entry.update(fields)
        rows.append(entry)
    return nid


class TestTFIDFClassification:

    def test_predict_with_matching_keywords(self, isolated_store):
        from app.services.intent_predict import IntentPredictService
        _seed_row("category", 类别名称="播放体验", 关键词集="播放,视频,音频,卡顿,缓冲,字幕",
                  优先级="1", 启用状态="已启用", status="已确认", 登记编号="CATE-S01",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("keyword_lib", 关键词="视频播放卡顿", 所属类别="播放体验", 匹配权重="1.0",
                  status="已确认", 登记编号="KW01", 添加日期="2026-11-29",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("keyword_lib", 关键词="音频断断续续", 所属类别="播放体验", 匹配权重="1.0",
                  status="已确认", 登记编号="KW02", 添加日期="2026-11-29",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("keyword_lib", 关键词="字幕不同步", 所属类别="播放体验", 匹配权重="1.0",
                  status="已确认", 登记编号="KW03", 添加日期="2026-11-29",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("keyword_lib", 关键词="视频缓冲", 所属类别="播放体验", 匹配权重="1.0",
                  status="已确认", 登记编号="KW04", 添加日期="2026-11-29",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("threshold", 参数名称="min_confidence", 当前阈值="0.10", status="已确认",
                  生效时间="2026-11-29", 调整原因="test", 登记编号="TH01",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("threshold", 参数名称="confidence_margin", 当前阈值="0.03", status="已确认",
                  生效时间="2026-11-29", 调整原因="test", 登记编号="TH02",
                  负责人="t", 生效版本="v1", 备注说明="")
        svc = IntentPredictService()
        result = svc.predict_intent("视频播放时画面一直卡顿")
        assert result["预测分类"] is not None, f"Got: {result}"
        assert not result.get("需人工复核", True)

    def test_low_confidence_triggers_review(self, isolated_store):
        from app.services.intent_predict import IntentPredictService
        _seed_row("category", 类别名称="播放体验", 关键词集="播放,视频", 启用状态="已启用",
                  status="已确认", 优先级="1", 登记编号="C01", 负责人="t",
                  生效版本="v1", 备注说明="")
        _seed_row("keyword_lib", 关键词="视频播放", 所属类别="播放体验", status="已确认",
                  匹配权重="1.0", 登记编号="K01", 添加日期="2026-11-29",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("threshold", 参数名称="min_confidence", 当前阈值="0.80", status="已确认",
                  生效时间="2026-11-29", 调整原因="test", 登记编号="T01",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("threshold", 参数名称="confidence_margin", 当前阈值="0.50", status="已确认",
                  生效时间="2026-11-29", 调整原因="test", 登记编号="T02",
                  负责人="t", 生效版本="v1", 备注说明="")
        svc = IntentPredictService()
        result = svc.predict_intent("今天心情不好怎么办")
        assert result.get("需人工复核", True) or result["置信度分数"] < 0.3

    def test_tokenize_chinese_bigram(self):
        from app.services.intent_predict import _tokenize
        tokens = _tokenize("视频播放")
        assert any(k in tokens for k in ("视频", "播放", "频播"))

    def test_tokenize_english_words(self):
        from app.services.intent_predict import _tokenize
        tokens = _tokenize("hello world video")
        assert tokens["hello"] > 0

    def test_compute_model_stats_returns_dict(self, isolated_store):
        from app.services.intent_predict import IntentPredictService
        stats = IntentPredictService().compute_model_stats()
        for k in ("total_predictions", "accuracy", "review_ratio"):
            assert k in stats


class TestInquiryService:

    def test_create_inquiry_auto_predicts(self, isolated_store):
        from app.services.inquiry import InquiryService
        from app.store import store
        _seed_row("category", 类别名称="播放体验", 关键词集="播放,视频,卡顿", 启用状态="已启用",
                  status="已确认", 优先级="1", 登记编号="C02", 负责人="t",
                  生效版本="v1", 备注说明="")
        _seed_row("keyword_lib", 关键词="视频播放", 所属类别="播放体验", status="已确认",
                  匹配权重="2.0", 登记编号="K02", 添加日期="2026-11-29",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("threshold", 参数名称="min_confidence", 当前阈值="0.05", status="已确认",
                  生效时间="2026-11-29", 调整原因="test", 登记编号="T03",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("threshold", 参数名称="confidence_margin", 当前阈值="0.01", status="已确认",
                  生效时间="2026-11-29", 调整原因="test", 登记编号="T04",
                  负责人="t", 生效版本="v1", 备注说明="")
        svc = InquiryService()
        entry, missing = svc.create_entry({
            "用户编号": "USR-001", "咨询内容": "视频播放一直卡顿怎么办",
            "咨询渠道": "在线客服", "负责人": "测试员",
        })
        assert not missing
        assert entry is not None
        preds = [r for r in store.rows("intent_predict")
                 if r.get("原始咨询") == "视频播放一直卡顿怎么办"]
        assert len(preds) > 0


class TestHumanReviewService:

    def test_submit_review_creates_label_data(self, isolated_store):
        from app.services.human_review import HumanReviewService
        from app.store import store
        _seed_row("human_review", id=999, 原预测分类="播放体验", 人工判定="内容检索",
                  修正原因="关键字不匹配", 复核人="tester", 登记编号="HUMA-0001",
                  负责人="tester", 生效版本="v1", 备注说明="",
                  status="草稿", pending=True, abnormal=False)
        svc = HumanReviewService()
        entry, msg = svc.run_action(999, "提交复核")
        assert entry is not None
        assert entry["status"] == "已确认"
        labels = [r for r in store.rows("label_tool") if "HUMA-0" in str(r.get("备注说明", ""))]
        assert len(labels) > 0


class TestCategoryService:

    def test_enable_category(self, isolated_store):
        from app.services.category import CategoryService
        from app.store import store
        with store.edit("category"):
            rows = store.rows("category")
            rows.append({"id": 99, "类别名称": "支付退款", "关键词集": "退款,支付",
                         "优先级": "2", "启用状态": "未启用",
                         "登记编号": "CATE-0099", "负责人": "t",
                         "生效版本": "v1", "备注说明": "",
                         "status": "草稿", "pending": True, "abnormal": False})
        svc = CategoryService()
        entry = store.find("category", 99)
        assert entry["启用状态"] == "未启用"
        updated, msg = svc.run_action(99, "启用类别")
        assert updated["启用状态"] == "已启用"
        assert updated["status"] == "已确认"


class TestKeywordLibService:

    def test_add_keyword(self, isolated_store):
        from app.services.keyword_lib import KeywordLibService
        svc = KeywordLibService()
        entry, missing = svc.create_entry({
            "关键词": "退款进度很慢", "所属类别": "支付退款", "匹配权重": "2.0",
        })
        assert not missing

    def test_get_category_keywords(self, isolated_store):
        from app.services.keyword_lib import KeywordLibService
        _seed_row("keyword_lib", 关键词="退款慢", 所属类别="支付退款", 匹配权重="1.0",
                  status="已确认", 登记编号="K03", 添加日期="2026-11-29",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("keyword_lib", 关键词="没收到退款", 所属类别="支付退款", 匹配权重="1.5",
                  status="已确认", 登记编号="K04", 添加日期="2026-11-29",
                  负责人="t", 生效版本="v1", 备注说明="")
        _seed_row("keyword_lib", 关键词="视频卡", 所属类别="播放体验", status="已确认",
                  匹配权重="1.0", 登记编号="K05", 添加日期="2026-11-29",
                  负责人="t", 生效版本="v1", 备注说明="")
        keywords = KeywordLibService().get_category_keywords("支付退款")
        assert len(keywords) >= 2


class TestSimilarCaseService:

    def test_find_similar_cases(self, isolated_store):
        from app.services.similar_case import SimilarCaseService
        _seed_row("inquiry", id=100, 用户编号="U100", 咨询内容="视频播放时出现卡顿和花屏",
                  咨询渠道="在线客服", 登记时间="2026-11-29", 登记编号="INQU-0100",
                  负责人="t", 生效版本="v1", 备注说明="",
                  status="已确认", pending=False, abnormal=False)
        results = SimilarCaseService().find_similar("视频播放时出现卡顿和花屏", top_k=3)
        assert len(results) > 0


class TestFeedbackService:

    def test_create_feedback_invalid_type(self, isolated_store):
        from app.services.feedback import FeedbackService
        entry, missing = FeedbackService().create_entry({
            "关联咨询": "INQU-0001", "反馈类型": "invalid_type", "反馈日期": "2026-11-29",
        })
        assert missing

    def test_handle_feedback_creates_review(self, isolated_store):
        from app.services.feedback import FeedbackService
        from app.store import store
        svc = FeedbackService()
        entry, missing = svc.create_entry({
            "关联咨询": "INQU-0001", "反馈类型": "分类错误", "反馈日期": "2026-11-29",
        })
        assert not missing
        updated, msg = svc.run_action(entry["id"], "受理反馈")
        assert updated["处理状态"] == "已处理"
        reviews = [r for r in store.rows("human_review") if "FEED" in str(r.get("备注说明", ""))]
        assert len(reviews) > 0


class TestRoutingService:

    def test_route_to_agent(self, isolated_store):
        from app.services.routing import RoutingService
        _seed_row("routing", id=1, 意图类别="播放体验", 目标坐席="张三", 转接条件="intent match",
                  优先级="10", 登记编号="ROUT-0001", 负责人="t", 生效版本="v1",
                  备注说明="", status="已确认", pending=False, abnormal=False)
        route = RoutingService().route_to_agent("播放体验")
        assert route is not None
        assert route["目标坐席"] == "张三"


class TestModelStatsService:

    def test_compute_current_stats(self, isolated_store):
        from app.services.model_stats import ModelStatsService
        stats = ModelStatsService().compute_current_stats()
        assert "total_predictions" in stats


class TestBatchLoadService:

    def test_create_batch_load(self, isolated_store):
        from app.services.batch_load import BatchLoadService
        entry, missing = BatchLoadService().create_entry({
            "数据来源": "关键词CSV导入", "导入数量": "100", "导入日期": "2026-11-29",
        })
        assert not missing
        assert entry["导入数量"] == 100

    def test_confirm_import_keywords(self, isolated_store):
        from app.services.batch_load import BatchLoadService
        svc = BatchLoadService()
        entry, missing = svc.create_entry({
            "数据来源": "关键词CSV导入", "导入数量": "5", "导入日期": "2026-11-29",
        })
        assert not missing
        updated, msg = svc.run_action(entry["id"], "确认导入")
        assert updated["status"] == "已确认"


class TestAgentService:

    def test_create_agent_invalid_status(self, isolated_store):
        from app.services.agent import AgentService
        entry, missing = AgentService().create_entry({
            "坐席姓名": "李四", "技能组": "技术支持", "在线状态": "invalid",
        })
        assert missing

    def test_create_valid_agent(self, isolated_store):
        from app.services.agent import AgentService
        entry, missing = AgentService().create_entry({
            "坐席姓名": "李四", "技能组": "技术支持", "在线状态": "在线",
        })
        assert not missing


class TestEscalationService:

    def test_create_escalation(self, isolated_store):
        from app.services.escalation import EscalationService
        entry, missing = EscalationService().create_entry({
            "咨询编号": "INQU-0001", "升级原因": "SLA超时",
            "当前处理": "处理中", "拟处理人": "高级经理",
        })
        assert not missing
        assert entry["abnormal"] is True


class TestTemplateReplyService:

    def test_enable_template(self, isolated_store):
        from app.services.template_reply import TemplateReplyService
        svc = TemplateReplyService()
        entry, missing = svc.create_entry({
            "模板名称": "视频播放回复", "适用类别": "播放体验", "话术内容": "请提供日志...",
        })
        assert not missing
        updated, msg = svc.run_action(entry["id"], "启用模板")
        assert updated["审核状态"] == "已启用"


class TestSlaService:

    def test_create_sla_overtime_detection(self, isolated_store):
        from app.services.sla import SlaService
        entry, missing = SlaService().create_entry({
            "咨询编号": "INQU-0001", "首次响应": "45分钟超时", "解决时长": "2小时",
        })
        assert not missing

    def test_mark_overtime_creates_escalation(self, isolated_store):
        from app.services.sla import SlaService
        from app.store import store
        svc = SlaService()
        entry, missing = svc.create_entry({
            "咨询编号": "INQU-0050", "首次响应": "30分钟内", "解决时长": "1小时",
        })
        assert not missing
        updated, msg = svc.run_action(entry["id"], "标记超时")
        assert updated["是否超时"] == "是"
        escs = [r for r in store.rows("escalation") if "SLA超时" in str(r.get("升级原因", ""))]
        assert len(escs) > 0

    def test_get_overtime_stats(self, isolated_store):
        from app.services.sla import SlaService
        stats = SlaService().get_overtime_stats()
        assert "total" in stats


class TestQualityService:

    def test_create_quality_check(self, isolated_store):
        from app.services.quality import QualityService
        entry, missing = QualityService().create_entry({
            "被检咨询": "INQU-0001", "质检标准": "话术规范", "抽检评分": "85",
        })
        assert not missing

    def test_low_score_abnormal(self, isolated_store):
        from app.services.quality import QualityService
        entry, missing = QualityService().create_entry({
            "被检咨询": "INQU-0002", "质检标准": "处理准确性", "抽检评分": "30",
        })
        assert entry["abnormal"] is True

    def test_get_quality_stats(self, isolated_store):
        from app.services.quality import QualityService
        _seed_row("quality", 被检咨询="IQ1", 质检标准="话术规范", 抽检评分="90", 整改意见="",
                  status="已确认", 登记编号="Q01", 负责人="t", 生效版本="v1", 备注说明="")
        stats = QualityService().get_quality_stats()
        assert "average" in stats


class TestKnowledgeService:

    def test_search_by_category(self, isolated_store):
        from app.services.knowledge import KnowledgeService
        _seed_row("knowledge", 条目标题="视频FAQ", 所属分类="播放体验", 内容摘要="常见播放问题",
                  更新日期="2026-11-29", status="已确认", 登记编号="K01",
                  负责人="t", 生效版本="v1", 备注说明="")
        results = KnowledgeService().search_by_category("播放体验")
        assert len(results) > 0

    def test_fulltext_search(self, isolated_store):
        from app.services.knowledge import KnowledgeService
        _seed_row("knowledge", 条目标题="退款流程", 所属分类="支付退款", 内容摘要="退款方法",
                  更新日期="2026-11-29", status="已确认", 登记编号="K02",
                  负责人="t", 生效版本="v1", 备注说明="")
        svc = KnowledgeService()
        assert len(svc.fulltext_search("退款")) > 0
        assert len(svc.fulltext_search("不存在xyz")) == 0


class TestLabelToolService:

    def test_submit_label_syncs_keywords(self, isolated_store):
        from app.services.label_tool import LabelToolService
        from app.store import store
        svc = LabelToolService()
        entry, missing = svc.create_entry({
            "原始文本": "怎么退款", "标注类别": "支付退款", "标注人员": "标注员A",
        })
        assert not missing
        updated, msg = svc.run_action(entry["id"], "提交标注")
        assert updated["status"] == "已确认"
        kws = [r for r in store.rows("keyword_lib") if "LABE" in str(r.get("备注说明", ""))]
        assert len(kws) > 0

    def test_get_training_dataset(self, isolated_store):
        from app.services.label_tool import LabelToolService
        _seed_row("label_tool", 原始文本="登录无验证码", 标注类别="账户登录", 标注人员="tester",
                  标注日期="2026-11-29", status="已确认", 登记编号="L01",
                  负责人="t", 生效版本="v1", 备注说明="")
        dataset = LabelToolService().get_training_dataset()
        assert len(dataset) > 0


class TestThresholdService:

    def test_update_threshold_revokes_old(self, isolated_store):
        from app.services.threshold import ThresholdService
        from app.store import store
        svc = ThresholdService()
        e1, m1 = svc.create_entry({
            "参数名称": "min_confidence", "当前阈值": "0.15", "生效时间": "2026-11-29",
        })
        e1, msg = svc.run_action(e1["id"], "更新阈值")
        e2, m2 = svc.create_entry({
            "参数名称": "min_confidence", "当前阈值": "0.25", "生效时间": "2026-11-30",
        })
        e2, msg = svc.run_action(e2["id"], "更新阈值")
        assert store.find("threshold", e1["id"])["status"] == "已撤回"
        assert store.find("threshold", e2["id"])["status"] == "已确认"

    def test_get_effective_threshold(self, isolated_store):
        from app.services.threshold import ThresholdService
        assert ThresholdService().get_effective_threshold("min_confidence") is None


class TestSeedData:

    def test_seed_data_has_all_modules(self, isolated_store):
        from app.store import store
        names = store.module_names()
        assert len(names) == 19
        assert "inquiry" in names
        assert "case_credential" in names

    def test_seed_data_has_content(self, isolated_store):
        from app.store import store
        for module in store.module_names():
            assert len(store.rows(module)) > 0, f"Module {module} empty"