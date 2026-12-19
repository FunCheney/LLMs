"""Span 语义口径的唯一表（L1 R3 / ADR-W13-01 决策 2）。

为什么不把这些常量散在埋点里
----------------------------
`llm/client.py`、`planner/`、`skills/executor.py`、`exporters/langfuse.py` 都要写
同一批属性名。各写一份的下场是「改了一处漏三处」：Langfuse 里 `gen_ai.usage.input_tokens`
和 `prompt_tokens` 各有一半数据，成本大盘按哪个聚合都不对。

规则：**新增字段先补这张表，再改埋点**。`OpenTelemetry.md` §3.1 的属性表是设计口径，
本文件是代码口径，两者一一对应；冲突时先改设计，再同步这里与 exporter。

四级命名里只有 `{index}` / `{name}` 是动态的：前者是有界序号，后者是工具名（有限集合）。
禁止把订单号、用户 id 这类高基数动态值写进 Span Name（§3.4），它们一律进 attributes。
"""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "HTTP_STATUS",
    "AGENT_ACTION",
    "A_UNKNOWN_COST_ATTEMPTS",
    "A_KNOWN_COST_MICROS",
    "A_MODEL_ATTEMPTS",
    "A_MODEL_CALLS",
    "A_SNAPSHOT_ID",
    "A_CALL_ID",
    "A_RECORDING_FAILED",
    "A_EXECUTOR_CALLS",
    "A_TOOL_SELECTED",
    "A_DECISION_COUNT",
    "A_DISPOSITION",
    "A_STOP_REASON",
    "A_RESULT_STATUS",
    "A_DECISION_SPAN_ID",
    "A_ACTION_ID",
    "A_NODE_ID",
    "A_EXECUTION_ID",
    "A_RUN_KEY",
    "A_AGENT_NAME",
    "A_CHECKPOINT_ID",
    "A_FINISH_REASON",
    "A_SAMPLED",
    "A_SESSION_ID",
    "A_STEP_INDEX",
    "A_TENANT_ID",
    "A_TOTAL_COST",
    "A_TOTAL_LATENCY_MS",
    "A_TOTAL_STEPS",
    "A_TOTAL_TOKENS",
    "A_USER_ID",
    "AGENT_RUN",
    "AGENT_STEP",
    "EVENT_APPROVAL",
    "EVENT_FIRST_TOKEN",
    "EVENT_GUARDRAIL",
    "EVENT_HOOK_ERROR",
    "GEN_AI_CHAT",
    "GEN_AI_REQUEST_MODEL",
    "GEN_AI_RESPONSE_FINISH",
    "GEN_AI_SYSTEM",
    "GEN_AI_USAGE_INPUT",
    "GEN_AI_USAGE_OUTPUT",
    "LANGFUSE_OBSERVATION_INPUT",
    "LANGFUSE_OBSERVATION_OUTPUT",
    "LANGFUSE_OBSERVATION_TYPE",
    "LEGACY_NAMES",
    "OBSERVATION_TYPE",
    "SpanKind",
    "TOOL_CATEGORY",
    "TOOL_EXECUTE",
    "TOOL_NAME",
    "TOOL_STATUS",
    "step_name",
    "tool_name",
]


class SpanKind(StrEnum):
    """Langfuse 的 observation 语义类型（§3.1）。"""

    AGENT = "agent"
    GENERATION = "generation"
    TOOL = "tool"
    RETRIEVER = "retriever"
    # 未归类的内部 span（测试里的 `request` / `outer` 等）
    INTERNAL = "span"


# -- 四级 Span 名 ----------------------------------------------------------- #

AGENT_RUN = "agent.run"
AGENT_STEP = "agent.step"
GEN_AI_CHAT = "gen_ai.chat"
TOOL_EXECUTE = "tool.execute"


def step_name(index: int) -> str:
    """`agent.step.{index}`。index 是有界序号，不是高基数 ID。"""
    return f"{AGENT_STEP}.{index}"


def tool_name(name: str) -> str:
    """`tool.execute.{name}`。name 是工具名（有限集合），动态参数放 attributes。"""
    return f"{TOOL_EXECUTE}.{name}"


# -- root / step 属性 ------------------------------------------------------- #

A_RUN_KEY = "agent.run_key"
A_EXECUTION_ID = "agent.execution_id"
A_NODE_ID = "agent.node_id"
A_ACTION_ID = "agent.action_id"
A_DECISION_SPAN_ID = "agent.decision_span_id"
A_RESULT_STATUS = "agent.result_status"
A_STOP_REASON = "agent.stop_reason"
A_DISPOSITION = "agent.disposition"
A_DECISION_COUNT = "agent.decision_count"
A_TOOL_SELECTED = "agent.tool_selected"
A_EXECUTOR_CALLS = "agent.executor_calls"
A_RECORDING_FAILED = "agent.recording_failed"
AGENT_ACTION = "agent.action"
HTTP_STATUS = "http.response.status_code"

# 一次逻辑模型请求 vs 一次真实尝试。Gateway 的 Span 粒度是"一次尝试"，
# 而重试/降级会让两者数量不等——把逻辑调用与真实请求分开记，才数得出重试与降级。
A_CALL_ID = "gen_ai.call_id"
A_SNAPSHOT_ID = "context.snapshot_id"
A_MODEL_CALLS = "agent.model_calls"
A_MODEL_ATTEMPTS = "agent.model_attempts"
# 成本只汇总去重后的尝试；超时等拿不到 usage 的尝试单独计数，
# 绝不能把"未知"当 0 混进已知总额里冒充总成本。
A_KNOWN_COST_MICROS = "agent.known_cost_usd_micros"
A_UNKNOWN_COST_ATTEMPTS = "agent.unknown_cost_attempts"

A_SESSION_ID = "session.id"
A_USER_ID = "user.id"
A_TENANT_ID = "langfuse.trace.metadata.tenant_id"
A_AGENT_NAME = "agent.name"
A_FINISH_REASON = "agent.finish_reason"  # completed / max_steps / interrupted / error
A_STEP_INDEX = "agent.step_index"
A_CHECKPOINT_ID = "state.checkpoint_id"  # 当前为 trace_id:turn 逻辑回放点
A_TOTAL_STEPS = "agent.total_steps"
A_TOTAL_COST = "agent.total_cost"
A_TOTAL_TOKENS = "agent.total_tokens"
A_TOTAL_LATENCY_MS = "agent.latency_ms"
A_SAMPLED = "agent.sampled"

# -- generation 属性（对齐 OTel GenAI 语义） -------------------------------- #

GEN_AI_SYSTEM = "gen_ai.system"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_USAGE_INPUT = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT = "gen_ai.usage.output_tokens"
GEN_AI_RESPONSE_FINISH = "gen_ai.response.finish_reasons"
LANGFUSE_OBSERVATION_TYPE = "langfuse.observation.type"
LANGFUSE_OBSERVATION_INPUT = "langfuse.observation.input"
LANGFUSE_OBSERVATION_OUTPUT = "langfuse.observation.output"

# -- tool 属性 -------------------------------------------------------------- #

TOOL_NAME = "tool.name"
TOOL_CATEGORY = "tool.category"  # local / mcp / sub_agent
TOOL_STATUS = "tool.status"

# -- Span Events（§3.2） ---------------------------------------------------- #

EVENT_FIRST_TOKEN = "gen_ai.first_token"
EVENT_GUARDRAIL = "agent.guardrail.triggered"
EVENT_APPROVAL = "agent.human_approval"
# W18：hook 自己抛错是"扩展点的故障"，与主链路故障分开记，
# 否则产品注册的观测 hook 一崩，审计里看起来像 agent 的正常护栏拦断。
EVENT_HOOK_ERROR = "agent.hook.error"

# -- 映射 ------------------------------------------------------------------- #

# key 用字符串值而不是 SpanKind 成员：`Span.kind` 的类型是 str（可能是
# StrEnum 成员，也可能是普通 str），exporter 直接 `.get(item.kind)` 才过得了类型检查。
# StrEnum 与 str 的 hash / 相等一致，所以传成员进来一样命中。
OBSERVATION_TYPE: dict[str, str] = {
    SpanKind.AGENT.value: "agent",
    SpanKind.GENERATION.value: "generation",
    SpanKind.TOOL.value: "tool",
    SpanKind.RETRIEVER.value: "retriever",
    SpanKind.INTERNAL.value: "span",
}

# 旧名 → 当前名。只给读旧报告 / 旧归因脚本用，**新埋点一律不写旧名**。
# 历史文档里的 `llm.call` / `request` / `task.step` 按 L3 规则保留当时事实。
LEGACY_NAMES: dict[str, str] = {
    "llm.call": GEN_AI_CHAT,
    "request": AGENT_RUN,
    "task.step": AGENT_STEP,
}
