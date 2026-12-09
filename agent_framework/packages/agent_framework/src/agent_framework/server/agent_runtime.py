"""运行时 agent loop 装配（W13 / ADR-W13-01 决策 5）。

在此之前，`planner/` 只活在 tests 与 `evals/scripts/w9/agent_paradigm_ab.py` 里，
生产 HTTP 服务是一条「请求 → 一次 gateway.chat()」的直线。于是 §3.1 的
`agent.step` / `tool.execute` 两层在生产里**没有宿主**，四级树只能画在文档上。

这个模块把 W9 的编排范式接进应用边界，装配顺序与离线对比脚本一致：
`LLMReasoner`（走 `LLMGateway`）→ `PlanExecutePlanner` → `StepRunner` →
`SkillExecutor`（内置 Skill 库 + 进程内 MCP server）。

两条安全边界（刻意的，不是"以后再补"）：

- 工具只接 `search` / `fetch` 两个**只读** server，不接 `workspace`；
  主体用 `Principal.anonymous()`，写操作 / 命令执行会被权限门拒绝。
  把一个带 shell 的工作区通过公开 HTTP 端点暴露出去是重大风险。
- 上游是 `StubSearchUpstream` / `StubFetchUpstream`：确定性、不联网，
  结果带 `synthetic` 语义。换真传输只需替换 `clients`，编排层不改。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..llm.client import LLMGateway
from ..planner.base import StepRunner, TaskResult
from ..planner.controls import AutonomyBudget
from ..planner.plan_execute import PlanExecutePlanner
from ..planner.reasoners import LLMReasoner
from ..retrieval.acl import Principal
from ..semantics import A_FINISH_REASON, A_TOTAL_COST, A_TOTAL_STEPS, A_TOTAL_TOKENS
from ..skills.executor import SkillExecutor
from ..skills.loader import SkillRegistry
from ..skills.servers import fetch_client, search_client
from ..tracing import current_span

__all__ = ["AgentRuntime", "build_agent_runtime"]

_MAX_STEP_REASONS = frozenset(
    {"max_steps", "max_tokens", "max_cost", "max_seconds", "max_replans"}
)
_INTERRUPTED_REASONS = frozenset({"plan_loop", "no_progress"})


@dataclass(slots=True)
class AgentRuntime:
    """一次请求一个 planner（有状态：预算 / 轨迹 / 观察窗口）。"""

    gateway: LLMGateway
    executor: SkillExecutor
    # 注入口：测试与离线演示可塞 ScriptedReasoner / PolicyReasoner，不碰真模型。
    reasoner: Any | None = None
    max_steps: int = 6
    principal: Principal = field(default_factory=Principal.anonymous)

    async def run(self, task: str, *, max_steps: int | None = None) -> TaskResult:
        reasoner = self.reasoner if self.reasoner is not None else LLMReasoner(
            client=self.gateway
        )
        runner = StepRunner(
            self.executor, principal=self.principal, stage="research"
        )
        budget = AutonomyBudget(
            max_steps=max_steps or self.max_steps,
            max_tokens=60_000,
            max_seconds=120.0,
        )
        planner = PlanExecutePlanner(
            reasoner=reasoner,
            runner=runner,
            budget=budget,
            observation_window=8,
        )
        result = await planner.run(task)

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
    gateway: LLMGateway, *, reasoner: Any | None = None
) -> AgentRuntime:
    """装配只读运行时。**不联网**：两个内置 MCP server 用桩上游。"""
    executor = SkillExecutor(
        registry=SkillRegistry(),
        clients={
            "search": search_client(),
            "fetch": fetch_client(),
        },
    )
    return AgentRuntime(gateway=gateway, executor=executor, reasoner=reasoner)
