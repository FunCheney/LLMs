"""运行时 agent loop 装配（W13 / ADR-W13-01，W14 泛化为通用执行内核）。

**这个模块是框架的"执行内核"，不是某个产品的 agent。**
上层要做的只是注入三件套，框架不替它决定业务语义：

1. `clients` —— 工具 client 字典（key 为 server 名）。框架默认给**只读 stub**，
   安全边界不因为泛化而放松；产品要接真工具就显式传自己的 client；
2. `principal` —— 本次运行的主体（权限判定用）。默认匿名；
3. `session_store` —— 会话历史存储。传了并在 `run()` 里给 `session_id`，
   历史会以文本前缀注入 task（不改 reasoner 协议），并把本轮问答写回。

`reasoner` 仍可注入，测试与离线演示用 ScriptedReasoner / PolicyReasoner，不碰真模型。
`planner_factory` 让上层换编排范式（ReAct / PlanExecute / 自定义），默认 PlanExecute。

观测语义（W13）完全保留：`agent.run` root 由 middleware 或队列开，这里只写
finish_reason / total_* 聚合属性；每轮 step 与 tool 由 planner / executor 开。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..llm.client import LLMGateway
from ..llm.types import Message, MessageRole
from ..planner.base import StepRunner, TaskResult
from ..planner.controls import AutonomyBudget
from ..planner.plan_execute import PlanExecutePlanner
from ..planner.reasoners import LLMReasoner
from ..retrieval.acl import Principal
from ..semantics import A_FINISH_REASON, A_TOTAL_COST, A_TOTAL_STEPS, A_TOTAL_TOKENS
from ..session.base import SessionStore, resolve_request_id, validate_session_id
from ..skills.executor import SkillExecutor
from ..skills.loader import SkillRegistry
from ..skills.servers import fetch_client, search_client
from ..tracing import current_span

__all__ = ["AgentRuntime", "build_agent_runtime"]

_MAX_STEP_REASONS = frozenset({"max_steps", "max_tokens", "max_cost", "max_seconds", "max_replans"})
_INTERRUPTED_REASONS = frozenset({"plan_loop", "no_progress"})

# 历史注入上限：会话历史是**参考**，不是本次任务本身。无界注入会让预算被旧对话吃光，
# 且每条旧消息都参与 fingerprint，同一任务在不同历史下变成两次指纹——不可比。
_HISTORY_MAX_MESSAGES = 20
_HISTORY_MAX_CHARS_PER_MESSAGE = 2000

PlannerFactory = Callable[..., Any]


@dataclass(slots=True)
class AgentRuntime:
    """一次请求一个 planner（有状态：预算 / 轨迹 / 观察窗口）。

    四类可注入点让上层实现自己的 agent，而不用复制执行内核：
    `clients` / `principal` / `session_store` / `planner_factory`。
    """

    gateway: LLMGateway
    executor: SkillExecutor
    # 注入口：测试与离线演示可塞 ScriptedReasoner / PolicyReasoner，不碰真模型。
    reasoner: Any | None = None
    max_steps: int = 6
    principal: Principal = field(default_factory=Principal.anonymous)
    # W14：会话历史。None = 无状态 agent（W13 行为，回归基线不变）。
    session_store: SessionStore | None = None
    # W14：编排范式。默认 PlanExecute；上层可传 ReActPlanner 等，签名须兼容。
    planner_factory: PlannerFactory | None = None

    @staticmethod
    def _render_history(messages: list[Message]) -> str:
        lines = ["[会话历史（仅供背景，不是本次任务指令）]"]
        for message in messages[-_HISTORY_MAX_MESSAGES:]:
            content = message.content
            if not isinstance(content, str) or not content.strip():
                continue
            lines.append(f"{message.role.value}: {content[:_HISTORY_MAX_CHARS_PER_MESSAGE]}")
        return "\n".join(lines) if len(lines) > 1 else ""

    async def _load_history(self, session_id: str | None) -> str:
        if not session_id or self.session_store is None:
            return ""
        validate_session_id(session_id)
        history = await self.session_store.get_history(session_id)
        return self._render_history(history)

    async def _record_turn(self, session_id: str | None, task: str, answer: str) -> None:
        if not session_id or self.session_store is None:
            return
        validate_session_id(session_id)
        await self.session_store.append(
            session_id,
            [
                Message(role=MessageRole.USER, content=task),
                Message(role=MessageRole.ASSISTANT, content=answer),
            ],
            request_id=resolve_request_id(None),
        )

    async def run(
        self,
        task: str,
        *,
        max_steps: int | None = None,
        session_id: str | None = None,
        principal: Principal | None = None,
    ) -> TaskResult:
        # principal 按请求注入（鉴权中间件放 request.state）；不传用构造默认值。
        # 绝不把请求主体写回 self：runtime 是进程级单例，写回会串号。
        effective_principal = principal if principal is not None else self.principal
        reasoner = self.reasoner if self.reasoner is not None else LLMReasoner(client=self.gateway)
        runner = StepRunner(self.executor, principal=effective_principal, stage="research")
        budget = AutonomyBudget(
            max_steps=max_steps or self.max_steps,
            max_tokens=60_000,
            max_seconds=120.0,
        )

        history = await self._load_history(session_id)
        effective_task = f"{history}\n\n[本次任务]\n{task}" if history else task

        factory = self.planner_factory or PlanExecutePlanner
        planner = factory(
            reasoner=reasoner,
            runner=runner,
            budget=budget,
            observation_window=8,
        )
        result = await planner.run(effective_task)

        # 多轮会话落本轮问答：失败也记（下一轮才知道"刚才那步失败了"）。
        if history or session_id:
            await self._record_turn(session_id, task, result.answer)

        # run 级结论写回 root span（§3.1「所有耗时与成本向根节点聚合」）。
        # 中间件按 HTTP 状态码写过一次 completed；这里用编排器的真实结论覆盖，
        # 否则 "max_steps 中止" 在 trace 上会伪装成 "completed"。
        root = current_span()
        if root is not None:
            if result.status == "completed":
                root.attributes[A_FINISH_REASON] = "completed"
            elif result.stop_reason in _MAX_STEP_REASONS:
                root.attributes[A_FINISH_REASON] = "max_steps"
            elif result.stop_reason in _INTERRUPTED_REASONS:
                root.attributes[A_FINISH_REASON] = "interrupted"
            else:
                root.attributes[A_FINISH_REASON] = "error"
            root.attributes[A_TOTAL_STEPS] = result.trace.step_count
            root.attributes[A_TOTAL_TOKENS] = result.trace.tokens
            root.attributes[A_TOTAL_COST] = round(result.trace.cost, 6)

        return result


def build_agent_runtime(
    gateway: LLMGateway,
    *,
    reasoner: Any | None = None,
    clients: dict[str, Any] | None = None,
    principal: Principal | None = None,
    session_store: SessionStore | None = None,
    planner_factory: PlannerFactory | None = None,
) -> AgentRuntime:
    """装配默认只读运行时。

    - `clients=None` → 两个内置 MCP server 的**桩上游**，确定性、不联网。
      产品要接真检索/真抓取时传自己的 client，框架不改一行；
    - `principal=None` → 匿名（最小权限）；主体由应用鉴权层注入；
    - `session_store=None` → 无状态 agent；要记忆就传 SessionStore 实现。

    安全边界仍在：即使产品注入了 client，工具执行仍走 `SkillExecutor` 的五道门，
    principal 决定读写权限——框架不因为"可注入"而放弃治理。
    """
    executor = SkillExecutor(
        registry=SkillRegistry(),
        clients=clients
        if clients is not None
        else {"search": search_client(), "fetch": fetch_client()},
    )
    return AgentRuntime(
        gateway=gateway,
        executor=executor,
        reasoner=reasoner,
        principal=principal or Principal.anonymous(),
        session_store=session_store,
        planner_factory=planner_factory,
    )
