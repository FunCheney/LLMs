"""指标：五层体系 + 基数控制。

**为什么分五层**：只做调用量、延迟、Token 的 Dashboard 只能回答"系统活着吗"，
回答不了"Agent 做得好不好"。后三层才是 Agent 框架的投入重点。

| 层 | 回答 | 来源 |
|---|---|---|
| 系统 | 服务健康吗 | 运行时直接计数 |
| 模型 | 模型花了多少 | Gateway 尝试 |
| 行为 | Agent 在干什么 | 轨迹投影 |
| 质量 | 任务真的完成了吗 | **独立评测**，不能从执行日志推断 |
| 成本效率 | 每个成功任务多少钱 | 质量 × 成本 |

**质量层不能由执行日志推断**：`execution_status=completed` 只说明程序跑完了，
不代表用户的问题被回答了。质量指标必须来自业务验证器、标注数据、用户反馈
或评审模型。缺少验证结论时记 `unknown`，绝不计入成功。

**基数控制是硬约束**：指标标签基数爆炸会打垮时序库。
`model` / `agent_name` / `status` / `tool` 可以做标签（有限集合）；
`user_id` / `run_id` / `trace_id` / `execution_id` **绝对不行**——它们留在
Trace 与日志里。`validate_labels` 在写入前拦，不靠约定。

**成本口径**：成本只由去重后的 `ModelAttempt` 汇总。Span、RunTrace、
RequestLog 各有成本数字，相加会重复计算。未知成本单独计数，不归零。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Protocol

__all__ = [
    "ALLOWED_LABELS",
    "Counter",
    "Gauge",
    "Histogram",
    "MetricsRegistry",
    "MetricSink",
    "MetricSample",
    "NoopSink",
    "build_registry",
    "default_registry",
    "iter_samples",
    "observe_duration",
    "observe_tokens",
    "validate_labels",
]

_LOG = logging.getLogger("agent_framework.metrics")

# 允许做标签的维度。刻意是白名单而不是黑名单：新增维度要经过评审，
# 而不是"忘了加进黑名单"就悄悄把基数打爆。
ALLOWED_LABELS: frozenset[str] = frozenset(
    {
        "agent_name",
        "model",
        "provider",
        "status",
        "stop_reason",
        "tool",
        "phase",
        "kind",
        "outcome",
        "error_code",
        "detector",
        "source",
    }
)

# 明确的禁止项。它们是**身份**不是**维度**，高基数且无聚合意义。
_FORBIDDEN_LABELS: frozenset[str] = frozenset(
    {"user_id", "run_id", "run_key", "trace_id", "span_id", "execution_id", "request_id",
     "session_id", "checkpoint_id", "node_id", "action_id", "call_id", "snapshot_id"}
)


def validate_labels(labels: Mapping[str, str]) -> dict[str, str]:
    """拦掉高基数标签。返回可安全使用的标签字典。

    违规时**丢弃该标签并记一次警告**，不抛异常：观测动作不能把业务请求打成 500。
    """

    safe: dict[str, str] = {}
    for key, value in labels.items():
        if key in _FORBIDDEN_LABELS or key not in ALLOWED_LABELS:
            _LOG.warning("metric label rejected key=%s", key)
            continue
        safe[key] = str(value)
    return safe


@dataclass(frozen=True, slots=True)
class MetricSample:
    """一次指标观测。`labels` 必须已经过 `validate_labels`。"""

    name: str
    value: float
    kind: str
    labels: tuple[tuple[str, str], ...] = ()
    at: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "kind": self.kind,
            "labels": dict(self.labels),
            "at": self.at,
        }


class MetricSink(Protocol):
    """指标出口。实现必须非阻塞——指标写入不能拖慢主链路。"""

    def record(self, sample: MetricSample) -> None: ...


class NoopSink:
    """默认出口。`import agent_framework` 不该产生任何指标上报。"""

    def record(self, sample: MetricSample) -> None:
        return None


class _Series:
    """一条时间序列的本地聚合。标签已规范化为排序元组，可安全做 dict key。"""

    __slots__ = ("count", "total", "minimum", "maximum", "buckets", "_hits")

    def __init__(self, buckets: Sequence[float] | None = None) -> None:
        self.count = 0
        self.total = 0.0
        self.minimum = float("inf")
        self.maximum = float("-inf")
        self.buckets = list(buckets) if buckets else []
        self._hits = [0] * (len(self.buckets) + 1)

    def observe(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)
        for index, bound in enumerate(self.buckets):
            if value <= bound:
                self._hits[index] += 1
                return
        self._hits[-1] += 1

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "count": self.count,
            "sum": round(self.total, 6),
            "min": None if self.count == 0 else round(self.minimum, 6),
            "max": None if self.count == 0 else round(self.maximum, 6),
        }
        if self.buckets:
            payload["buckets"] = {
                str(bound): self._hits[i] for i, bound in enumerate(self.buckets)
            }
            payload["overflow"] = self._hits[-1]
        return payload


class MetricsRegistry:
    """进程内指标聚合器。

    **它不是时序库**：只做本地聚合，供 exporter 拉取或测试断言。
    真正的时间序列存储由 `MetricSink` 决定（Prometheus / OTLP / 内存）。
    """

    def __init__(self, sink: MetricSink | None = None) -> None:
        self._sink = sink or NoopSink()
        self._lock = Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], _Series] = {}

    def counter(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted(validate_labels(labels).items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value
        self._sink.record(MetricSample(name, value, "counter", key[1], time.time()))

    def gauge(self, name: str, value: float, **labels: str) -> None:
        key = (name, tuple(sorted(validate_labels(labels).items())))
        with self._lock:
            self._gauges[key] = value
        self._sink.record(MetricSample(name, value, "gauge", key[1], time.time()))

    def observe(
        self, name: str, value: float, *, buckets: Sequence[float] | None = None, **labels: str
    ) -> None:
        key = (name, tuple(sorted(validate_labels(labels).items())))
        with self._lock:
            series = self._histograms.get(key)
            if series is None:
                series = _Series(buckets)
                self._histograms[key] = series
            series.observe(value)
        self._sink.record(MetricSample(name, value, "histogram", key[1], time.time()))

    @contextmanager
    def timer(
        self, name: str, *, buckets: Sequence[float] | None = None, **labels: str
    ) -> Iterator[None]:
        """量一段耗时。用单调时钟，不受校时影响。"""

        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            self.observe(name, elapsed, buckets=buckets or DURATION_BUCKETS, **labels)

    # -- 读 --------------------------------------------------------------- #

    def value(self, name: str, **labels: str) -> float:
        key = (name, tuple(sorted(validate_labels(labels).items())))
        with self._lock:
            if key in self._counters:
                return self._counters[key]
            if key in self._gauges:
                return self._gauges[key]
            series = self._histograms.get(key)
            return series.total if series else 0.0

    def series(self, name: str) -> dict[tuple[tuple[str, str], ...], dict[str, Any]]:
        with self._lock:
            out: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
            for (key_name, labels), value in self._counters.items():
                if key_name == name:
                    out[labels] = {"kind": "counter", "value": value}
            for (key_name, labels), value in self._gauges.items():
                if key_name == name:
                    out[labels] = {"kind": "gauge", "value": value}
            for (key_name, labels), item in self._histograms.items():
                if key_name == name:
                    out[labels] = {"kind": "histogram", **item.as_dict()}
            return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counters": {
                    f"{name}{dict(labels)}": value
                    for (name, labels), value in self._counters.items()
                },
                "gauges": {
                    f"{name}{dict(labels)}": value
                    for (name, labels), value in self._gauges.items()
                },
                "histograms": {
                    f"{name}{dict(labels)}": item.as_dict()
                    for (name, labels), item in self._histograms.items()
                },
            }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


# --------------------------------------------------------------------------- #
# 五层指标名（口径唯一表，与 261215 §6 对齐）
# --------------------------------------------------------------------------- #

# -- 系统层 ------------------------------------------------------------------ #
M_RUNS_TOTAL = "agent_runs_total"
M_RUNS_ACTIVE = "agent_runs_active"
M_RUN_DURATION = "agent_run_duration_seconds"
M_QUEUE_WAIT = "agent_queue_wait_seconds"
M_RUN_ERRORS = "agent_run_errors_total"
M_RUN_TIMEOUTS = "agent_run_timeouts_total"

# -- 模型层 ------------------------------------------------------------------ #
M_LLM_REQUESTS = "llm_requests_total"
M_LLM_INPUT_TOKENS = "llm_input_tokens_total"
M_LLM_OUTPUT_TOKENS = "llm_output_tokens_total"
M_LLM_TTFT = "llm_ttft_seconds"
M_LLM_DURATION = "llm_request_duration_seconds"
M_LLM_RETRIES = "llm_retries_total"
M_LLM_FALLBACKS = "llm_fallbacks_total"
M_LLM_COST = "llm_cost_usd_total"
# 拿不到 usage 的尝试。**绝不并进 M_LLM_COST**：把未知当 0 会让总成本在
# 故障期间看起来反而下降。
M_LLM_UNKNOWN_COST = "llm_unknown_cost_attempts_total"

# -- 行为层 ------------------------------------------------------------------ #
M_STEPS_PER_RUN = "agent_steps_per_run"
M_TOOL_CALLS_PER_RUN = "agent_tool_calls_per_run"
M_REPLANS = "agent_replans_total"
M_LOOPS = "agent_loops_total"
M_CONTEXT_TOKENS = "agent_context_tokens"
M_CONTEXT_COMPRESSIONS = "agent_context_compressions_total"
M_BUDGET_EXHAUSTIONS = "agent_budget_exhaustions_total"
M_HANDOFFS = "agent_handoffs_total"
M_HUMAN_INTERVENTIONS = "agent_human_interventions_total"

# -- 质量层（必须由独立评测产出） -------------------------------------------- #
M_TASK_SUCCESS = "eval_task_success_rate"
M_TOOL_SELECTION_ACCURACY = "eval_tool_selection_accuracy"
M_TOOL_ARGUMENT_ACCURACY = "eval_tool_argument_accuracy"
M_GROUNDEDNESS = "eval_groundedness"
M_CITATION_ACCURACY = "eval_citation_accuracy"
M_RETRIEVAL_RECALL = "eval_retrieval_recall"
M_CONSTRAINT_SATISFACTION = "eval_constraint_satisfaction"
M_USER_SATISFACTION = "eval_user_satisfaction"
M_RECOVERY_RATE = "eval_recovery_rate"
# 评测覆盖率。未评测的任务**不能**直接计为成功——分母不清的成功率是假的。
M_EVAL_COVERAGE = "eval_coverage_rate"

# -- 成本效率层 -------------------------------------------------------------- #
M_COST_PER_SUCCESS = "agent_cost_per_successful_task"

# -- 观测系统自身 ------------------------------------------------------------ #
M_TELEMETRY_QUEUE_SIZE = "telemetry_queue_size"
M_TELEMETRY_DROPPED = "telemetry_dropped_spans_total"
M_TELEMETRY_EXPORT_ERRORS = "telemetry_export_errors_total"
M_TELEMETRY_EXPORT_DURATION = "telemetry_export_duration_seconds"
M_TELEMETRY_BUFFER_BYTES = "telemetry_buffer_bytes"
M_TELEMETRY_REDACTION_ERRORS = "telemetry_redaction_errors_total"

# 耗时类指标的默认分桶（秒）。10 个桶足够看分布，太多会放大存储。
DURATION_BUCKETS: tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
TOKEN_BUCKETS: tuple[float, ...] = (256, 1024, 4096, 8192, 16384, 32768, 65536, 131072)


@dataclass(slots=True)
class _DefaultRegistry:
    registry: MetricsRegistry = field(default_factory=MetricsRegistry)


_default = _DefaultRegistry()


def build_registry(sink: MetricSink | None = None) -> MetricsRegistry:
    """新建一个独立 registry。测试用这个，避免污染进程默认实例。"""

    return MetricsRegistry(sink)


def default_registry() -> MetricsRegistry:
    """进程默认 registry。埋点用它，测试自己 `build_registry()`。"""

    return _default.registry


def observe_duration(name: str, seconds: float, **labels: str) -> None:
    default_registry().observe(name, seconds, buckets=DURATION_BUCKETS, **labels)


def observe_tokens(name: str, tokens: int, **labels: str) -> None:
    default_registry().observe(name, float(tokens), buckets=TOKEN_BUCKETS, **labels)


def iter_samples(registry: MetricsRegistry) -> Iterable[dict[str, Any]]:
    """把本地聚合摊平成样本列表。exporter 用它做拉取式上报。"""

    for kind in ("counters", "gauges", "histograms"):
        for key, value in registry.snapshot()[kind].items():
            yield {"series": key, "kind": kind.rstrip("s"), "value": value}


# --------------------------------------------------------------------------- #
# 具名句柄：让埋点写起来是 `counter.inc()` 而不是 `registry.counter(...)`
# --------------------------------------------------------------------------- #


class Counter:
    """单调递增计数。标签在构造时绑定，调用点只管 `.inc()`。"""

    __slots__ = ("_registry", "_name", "_labels")

    def __init__(self, name: str, registry: MetricsRegistry | None = None, **labels: str) -> None:
        self._registry = registry or default_registry()
        self._name = name
        self._labels = labels

    def inc(self, value: float = 1.0) -> None:
        self._registry.counter(self._name, value, **self._labels)


class Gauge:
    """可增可减的瞬时值。活跃任务数、队列深度这类用这个。"""

    __slots__ = ("_registry", "_name", "_labels")

    def __init__(self, name: str, registry: MetricsRegistry | None = None, **labels: str) -> None:
        self._registry = registry or default_registry()
        self._name = name
        self._labels = labels

    def set(self, value: float) -> None:
        self._registry.gauge(self._name, value, **self._labels)

    def value(self) -> float:
        return self._registry.value(self._name, **self._labels)


class Histogram:
    """分布观测。分桶在构造时绑定，保证同一指标每次用同一组桶。"""

    __slots__ = ("_registry", "_name", "_labels", "_buckets")

    def __init__(
        self,
        name: str,
        registry: MetricsRegistry | None = None,
        *,
        buckets: Sequence[float] | None = None,
        **labels: str,
    ) -> None:
        self._registry = registry or default_registry()
        self._name = name
        self._labels = labels
        self._buckets = buckets

    def observe(self, value: float) -> None:
        self._registry.observe(self._name, value, buckets=self._buckets, **self._labels)