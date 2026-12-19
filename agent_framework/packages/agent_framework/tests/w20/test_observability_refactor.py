"""W20：可观测系统重构后新增模块的行为测试。

重点验证四件容易出错的事：

1. 脱敏**不能**误伤计量属性（`input_tokens` 是数字不是正文）；
2. L3 凭据不留任何痕迹；
3. 检测器**只发现不阻断**，且各自边界正确；
4. 观测系统自身的丢包计数可见。
"""

from __future__ import annotations

import pytest
from agent_framework.observability.detectors import (
    BudgetDetector,
    GoalDriftDetector,
    LoopDetector,
    NoProgressDetector,
    RedundantCallDetector,
    RetryDetector,
    Severity,
    ToolMisuseDetector,
    build_detectors,
    run_detectors,
)
from agent_framework.observability.metrics import (
    ALLOWED_LABELS,
    Counter,
    Gauge,
    Histogram,
    MetricsRegistry,
    build_registry,
    validate_labels,
)
from agent_framework.observability.processors.redaction import (
    DataLevel,
    RedactionPolicy,
    Redactor,
    classify_key,
)
from agent_framework.observability.processors.sampling import TailSampler, should_keep

# --------------------------------------------------------------------------- #
# 脱敏：L0–L3 分级
# --------------------------------------------------------------------------- #


class _ExplodingMapping(dict):
    """读取时抛错的映射，用来验证脱敏的兜底分支。"""

    def items(self):  # noqa: ANN201 - 测试桩
        raise RuntimeError("boom")


class TestRedactionLevels:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("gen_ai.usage.input_tokens", DataLevel.L0_METADATA),
            ("gen_ai.usage.output_tokens", DataLevel.L0_METADATA),
            ("agent.latency_ms", DataLevel.L0_METADATA),
            ("agent.result_status", DataLevel.L0_METADATA),
            ("cost", DataLevel.L1_IDENTITY),
            ("content", DataLevel.L2_CONTENT),
            ("langfuse.observation.input", DataLevel.L2_CONTENT),
            ("api_key", DataLevel.L3_SECRET),
            ("authorization", DataLevel.L3_SECRET),
            ("token", DataLevel.L3_SECRET),
        ],
    )
    def test_classify_key(self, key: str, expected: DataLevel) -> None:
        assert classify_key(key) is expected

    def test_token_measure_is_not_secret(self) -> None:
        """`_tokens` 是计量不是凭据。

        合并成一条正则会让成本看板整片归零——而归零的看板看起来一切正常，
        比泄露更隐蔽。
        """

        assert classify_key("input_tokens") is DataLevel.L0_METADATA
        assert classify_key("token_count") is DataLevel.L0_METADATA

    def test_access_token_is_secret(self) -> None:
        """单数 `_token` 结尾一律按凭据处理，宁可多拦不可漏。"""

        assert classify_key("access_token") is DataLevel.L3_SECRET
        assert classify_key("refresh_token") is DataLevel.L3_SECRET

    def test_metric_attributes_survive_redaction(self) -> None:
        """脱敏不能把 token 与成本统计抹掉。"""

        redactor = Redactor(RedactionPolicy())
        out = redactor.redact(
            {"gen_ai.usage.input_tokens": 30, "cost": 0.25, "agent.model_calls": 3}
        )
        assert out == {"gen_ai.usage.input_tokens": 30, "cost": 0.25, "agent.model_calls": 3}

    def test_content_becomes_fingerprint(self) -> None:
        redactor = Redactor(RedactionPolicy())
        out = redactor.redact({"content": "用户的原始输入"})
        assert out["content"]["len"] == 7
        assert "tag" in out["content"]
        assert "用户的原始输入" not in str(out)

    def test_capture_content_requires_explicit_opt_in(self) -> None:
        redactor = Redactor(RedactionPolicy(capture_content=True))
        assert redactor.redact({"content": "hello"})["content"] == "hello"

    def test_secret_leaves_no_trace(self) -> None:
        """L3 不留任何痕迹——"已脱敏"这个信号本身也是信息。"""

        redactor = Redactor(RedactionPolicy())
        out = redactor.redact({"api_key": "sk-abcdef123456"})
        assert out == {"api_key": "[redacted:l3]"}
        assert "sk-" not in str(out)

    def test_nested_secret_is_caught(self) -> None:
        """只看顶层会漏掉嵌套形状。"""

        redactor = Redactor(RedactionPolicy())
        out = redactor.redact({"error": {"detail": {"api_key": "sk-secret"}}})
        assert out["error"]["detail"]["api_key"] == "[redacted:l3]"

    def test_depth_and_items_are_bounded(self) -> None:
        """工具返回 10MB 列表时，观测系统不能跟着 OOM。"""

        redactor = Redactor(RedactionPolicy(max_items=3, max_depth=2))
        out = redactor.redact({"items": list(range(100))})
        assert len(out["items"]) == 4  # 3 条 + 截断标记
        assert out["items"][-1] == {"_truncated_items": 97}

    def test_unserializable_object_becomes_type_name(self) -> None:
        """异常对象绝不能 str()——`str(exc)` 可能带正文与凭据。"""

        class Weird:
            def __str__(self) -> str:
                return "secret payload"

        redactor = Redactor(RedactionPolicy())
        out = redactor.redact({"x": Weird()})
        assert out["x"] == {"type": "Weird"}
        assert "secret" not in str(out)

    def test_redaction_failure_never_raises(self) -> None:
        """脱敏抛错最多丢一条观测，绝不能把业务请求打成 500。"""

        redactor = Redactor(RedactionPolicy())
        redactor.redact({"x": _ExplodingMapping()})
        assert redactor.errors == 1


# --------------------------------------------------------------------------- #
# 采样
# --------------------------------------------------------------------------- #


class TestSampling:
    def test_deterministic(self) -> None:
        """同一 trace 重跑结论一致——可复现是排障的前提。"""

        first = [should_keep("trace_abc", 0.5) for _ in range(20)]
        assert len(set(first)) == 1

    def test_ratio_bounds(self) -> None:
        assert should_keep("t", 1.0) is True
        assert should_keep("t", 0.0) is False

    def test_errors_kept_at_zero_ratio(self) -> None:
        class S:
            status = "error"
            latency_ms = 1.0
            attributes: dict = {}

        sampler = TailSampler(ratio=0.0)
        assert sampler.decide("t", [S()]).keep is True

    def test_semantic_failure_kept_at_zero_ratio(self) -> None:
        """HTTP 200 + 预算耗尽必须保留——这正是最需要查的那类。"""

        class S:
            status = "ok"
            latency_ms = 1.0
            attributes = {"agent.result_status": "partial"}

        sampler = TailSampler(ratio=0.0)
        decision = sampler.decide("t", [S()])
        assert decision.keep is True
        assert decision.reason == "semantic_failure"

    def test_discarded_is_counted(self) -> None:
        """丢数据必须可见，否则"变少"和"没发生"在看板上是同一件事。"""

        class S:
            status = "ok"
            latency_ms = 1.0
            attributes: dict = {}

        sampler = TailSampler(ratio=0.0)
        sampler.decide("t", [S()])
        assert sampler.discarded == 1


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #


class TestMetrics:
    def test_high_cardinality_labels_rejected(self) -> None:
        """身份不是维度。run_id / user_id 进标签会打垮时序库。"""

        assert validate_labels({"run_id": "r1", "user_id": "u1"}) == {}
        assert validate_labels({"model": "gpt", "status": "ok"}) == {
            "model": "gpt",
            "status": "ok",
        }

    def test_unknown_label_rejected(self) -> None:
        assert validate_labels({"order_id": "123"}) == {}

    def test_allowed_labels_are_whitelist(self) -> None:
        assert "model" in ALLOWED_LABELS
        assert "run_id" not in ALLOWED_LABELS

    def test_counter_gauge_histogram_handles(self) -> None:
        registry = build_registry()
        Counter("x_total", registry, model="m").inc()
        Counter("x_total", registry, model="m").inc(2)
        assert registry.value("x_total", model="m") == 3.0

        gauge = Gauge("x_active", registry)
        gauge.set(5)
        assert gauge.value() == 5.0

        Histogram("x_dur", registry, buckets=[1.0, 10.0]).observe(3.0)
        series = registry.series("x_dur")
        assert series[()]["count"] == 1

    def test_bool_not_counted_as_number(self) -> None:
        """bool 是 int 的子类，不排除的话 `sampled=True` 会被当成 1 累加。"""

        from agent_framework.observability.processors.aggregation import first_number

        assert first_number({"sampled": True}, ("sampled",)) == 0.0
        assert first_number({"n": 5}, ("n",)) == 5.0

    def test_timer_uses_duration_buckets(self) -> None:
        registry = build_registry()
        with registry.timer("x_seconds"):
            pass
        series = registry.series("x_seconds")
        assert series[()]["count"] == 1

    def test_reset_isolates_tests(self) -> None:
        registry = MetricsRegistry()
        registry.counter("y_total")
        registry.reset()
        assert registry.value("y_total") == 0.0


# --------------------------------------------------------------------------- #
# 检测器
# --------------------------------------------------------------------------- #


class _Action:
    def __init__(
        self,
        action_id: str,
        tool: str = "search",
        args_tag: str = "t1",
        status: str = "ok",
        code: str = "",
        representation: str = "",
        executor_called: bool = True,
    ) -> None:
        self.action_id = action_id
        self.tool = tool
        self.args_tag = args_tag
        self.status = status
        self.code = code
        self.representation = representation
        self.executor_called = executor_called


class TestDetectors:
    def test_loop_detects_consecutive_repeats(self) -> None:
        actions = [_Action(f"a{i}", args_tag="same") for i in range(4)]
        findings = LoopDetector(threshold=3).inspect(actions)
        assert len(findings) == 1
        assert findings[0].code == "repeated_action"
        assert findings[0].count == 4
        assert findings[0].action == "trigger_replan"

    def test_loop_ignores_alternating(self) -> None:
        """A→B→A→B 不是循环——那可能是合理的对比查询。"""

        actions = [
            _Action("a1", tool="x"),
            _Action("a2", tool="y"),
            _Action("a3", tool="x"),
            _Action("a4", tool="y"),
        ]
        assert LoopDetector(threshold=3).inspect(actions) == []

    def test_loop_separates_same_tool_different_args(self) -> None:
        actions = [_Action(f"a{i}", args_tag=f"t{i}") for i in range(4)]
        assert LoopDetector(threshold=3).inspect(actions) == []

    def test_no_progress_excludes_placeholder(self) -> None:
        """续跑跳过的占位符不是新信息。算成进展会让空转看起来一切正常。"""

        actions = [
            _Action(f"a{i}", representation="placeholder", executor_called=False)
            for i in range(3)
        ]
        findings = NoProgressDetector(window=3).inspect(actions)
        assert len(findings) == 1
        assert findings[0].code == "no_effective_result"

    def test_no_progress_silent_when_progress_made(self) -> None:
        actions = [_Action(f"a{i}") for i in range(4)]
        assert NoProgressDetector(window=3).inspect(actions) == []

    def test_retry_detects_repeated_error_code(self) -> None:
        """参数每次都变但错误码一直是 INVALID_ARGUMENT，是重试不是循环。"""

        actions = [
            _Action(f"a{i}", args_tag=f"t{i}", status="error", code="INVALID_ARGUMENT")
            for i in range(3)
        ]
        findings = RetryDetector(threshold=3).inspect(actions)
        assert len(findings) == 1
        assert findings[0].action == "surface_error"

    def test_tool_misuse_argument_failures(self) -> None:
        actions = [
            _Action(f"a{i}", status="error", code="INVALID_ARGUMENT") for i in range(2)
        ]
        findings = ToolMisuseDetector(threshold=2).inspect(actions)
        assert findings[0].code == "argument_validation_failure"

    def test_redundant_call_only_reports_gaps(self) -> None:
        """紧邻的重复由 LoopDetector 负责，避免同一故障报两次。"""

        adjacent = [_Action(f"a{i}", args_tag="same") for i in range(3)]
        assert RedundantCallDetector(min_gap=2).inspect(adjacent) == []

        spread = [
            _Action("a0", args_tag="same"),
            _Action("a1", tool="other", args_tag="x"),
            _Action("a2", tool="other", args_tag="y"),
            _Action("a3", args_tag="same"),
        ]
        findings = RedundantCallDetector(min_gap=2).inspect(spread)
        assert len(findings) == 1
        assert findings[0].severity == Severity.INFO

    def test_budget_unknown_cost_is_exposure_not_zero(self) -> None:
        """把未知当 0 会让预算检测在故障期间"看起来很宽裕"。"""

        class Usage:
            known_input_tokens = 100
            known_output_tokens = 0
            known_usd = 0.0
            unknown_cost_attempts = 5

        findings = BudgetDetector(token_budget=100, warn_ratio=0.8).inspect(
            [], usage=Usage()
        )
        assert len(findings) == 1
        evidence = dict(findings[0].evidence)
        assert evidence["unknown_cost_attempts"] == 5

    def test_budget_silent_when_unknown_budget(self) -> None:
        """预算未知时静默，而不是用默认值瞎猜。"""

        class Usage:
            known_input_tokens = 10**9
            known_output_tokens = 0
            known_usd = 0.0
            unknown_cost_attempts = 0

        assert BudgetDetector().inspect([], usage=Usage()) == []

    def test_goal_drift_is_info_only(self) -> None:
        """目标漂移没有业务语义时只是提示，不参与自动处置。"""

        actions = [_Action(f"a{i}", tool=f"tool{i}") for i in range(6)]
        findings = GoalDriftDetector().inspect(actions)
        assert len(findings) == 1
        assert findings[0].severity == Severity.INFO

    def test_detector_failure_does_not_break_others(self) -> None:
        """检测器抛错只记日志，不影响其他检测器与主链路。"""

        class Broken:
            name = "broken"

            def inspect(self, actions, **context):
                raise RuntimeError("boom")

        actions = [_Action(f"a{i}", args_tag="same") for i in range(4)]
        findings = run_detectors([Broken(), LoopDetector(threshold=3)], actions)
        assert any(f.detector == "loop" for f in findings)

    def test_build_detectors_without_budget(self) -> None:
        detectors = build_detectors()
        assert len(detectors) == 8
