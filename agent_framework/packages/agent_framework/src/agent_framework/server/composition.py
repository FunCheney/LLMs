"""统一装配根（W16）：把进程级共享组件收在一处，且每样只建一次。

## 为什么需要这个模块

W14 收敛了「框架给机制、产品给语义」的边界，W15 把审批与护栏接进了执行内核，
但装配动作仍散在四处：`create_app()` 建 prompt 与 agent runtime、
`ensure_tools()` 建 `SkillRegistry` + `ApprovalGate` + `BehaviorMonitor`、
`ensure_guardrails()` 再建一个 `GuardrailPipeline`、框架自己的 `create_app()`
又建一份 session store。结果是：

- `ToolRuntime` 与 `AgentRuntime` 各持一个 `SkillRegistry`：外部 Skill 只在一个里可见；
- 审批门有两个候选实例（W10 的注释已经记过「人在两边各被问一次」的坑）；
- `GuardrailPipeline` 与审批门不共享行为监控，告警口径分裂；
- prompt 绑定、session store 谁建谁关没有单一归属。

这里不做新能力，只把**已经存在的组件**按「一次装配、多处引用」接起来。
W14 的分工不变：框架只给默认只读 stub，产品要接真工具仍由上层注入 `clients`。

## 为什么 registry 必须唯一

Skill 注册表是「这个 agent 会什么」的单一事实来源。两份注册表意味着
`/v1/tools` 看到的与 `/v1/agent/run` 能做的不一致——而且是**静默**不一致：
调用方按列表选了一个工具，agent loop 却报 `tool_not_found`。
所以这里把注册表建成一个实例，工具面与 agent 面都引用它。

## 为什么审批门与行为监控也唯一

`ApprovalGate` 的幂等键按 (skill, arguments) 算。两个 gate 会让同一动作
挂两条 pending，批了一边另一边还拦着。`BehaviorMonitor` 若分成两份，
`/v1/approvals` 上看到的频率告警就不是 agent loop 实际观察到的那一份。
两者都由装配根建一次，护栏管线复用同一实例。

## 惰性组件怎么处理

检索（18–20s 模型加载）与 PG 记忆仍由产品侧惰性装配——放进启动路径会
让 healthcheck 超时。装配根不提前建它们，只提供 `attach_memory()` 作为
「建好之后登记到这里」的单一挂点：`/health` 与快照从此能查到当前状态，
而不必再去翻 `app.state` 的多个字段。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ..config import Settings
from ..guardrails import ApprovalGate, BehaviorMonitor, GuardrailPipeline
from ..llm.client import LLMGateway
from ..observability import Recorder
from ..prompts import bind_observability
from ..retrieval.acl import Principal
from ..runtime import build_checkpoint_store, register_prompt_modules
from ..runtime.checkpoint import CheckpointStore
from ..runtime.hooks import HookRegistry
from ..session.base import SessionStore
from ..session.factory import build_session_store
from ..skills.loader import SkillRegistry
from .agent_runtime import AgentRuntime, PlannerFactory, build_agent_runtime

__all__ = ["RuntimeStack", "build_runtime_stack"]


@dataclass(slots=True)
class RuntimeStack:
    """一次装配的全部共享组件。`app.state.stack` 只放这一份。

    字段刻意都是**实例**而不是工厂：判断「是不是同一套东西」只能靠身份比较，
    传一个「配置相同的新实例」在这里不算共享。
    """

    settings: Settings
    gateway: LLMGateway
    # 唯一注册表：工具面（/v1/tools）与执行内核（/v1/agent/run）共用。
    registry: SkillRegistry
    # 唯一审批门与行为监控：挂起、幂等、频率告警只有一处真相。
    approvals: ApprovalGate
    behavior: BehaviorMonitor
    guardrail: GuardrailPipeline
    session_store: SessionStore | None
    # W17：断点存储。装配根默认建一份进程内实例，产品可替换成 PG/Redis 实现。
    checkpoint: CheckpointStore
    # W18：生命周期 hooks。产品一次性注册，工具面与 agent 面共享同一注册表。
    hooks: HookRegistry
    agent_runtime: AgentRuntime
    # 生效的 prompt 版本（带指纹）。没有外置资产时是空字典，不伪造版本。
    prompt_versions: dict[str, str] = field(default_factory=dict)
    # 惰性装配的记忆运行时：建好之后由产品侧 attach 进来，不在启动时加载模型。
    memory: Any | None = None

    def attach_memory(self, runtime: Any) -> None:
        """登记惰性装配出来的记忆运行时。重复 attach 是幂等的（覆盖同一槽位）。"""
        self.memory = runtime


def build_runtime_stack(
    gateway: LLMGateway,
    *,
    settings: Settings | None = None,
    prompt_modules: Iterable[str] = (),
    clients: dict[str, Any] | None = None,
    registry: SkillRegistry | None = None,
    approvals: ApprovalGate | None = None,
    behavior: BehaviorMonitor | None = None,
    guardrail: GuardrailPipeline | None = None,
    session_store: SessionStore | None = None,
    principal: Principal | None = None,
    reasoner: Any | None = None,
    planner_factory: PlannerFactory | None = None,
    checkpoint: CheckpointStore | None = None,
    hooks: HookRegistry | None = None,
    parallel_tools: bool | None = None,
    max_parallel: int | None = None,
    recorder: Recorder | None = None,
    bind_prompts: bool = True,
) -> RuntimeStack:
    """一次性装配。所有可选参数都是「替换默认实例」的注入口。

    - `registry=None` → 新建一个并扫描 `tools_skills_dir`；传了就不再扫描，
      避免把调用方已有的 Skill 重复注册一遍；
    - `session_store=None` → 按 `settings.session_backend` 建（memory / redis）；
    - `clients=None` → agent loop 用框架默认的只读 stub。产品要让它调真工具，
      传自己的 client 字典——此时它自动复用本装配根的审批门，不需要另建 gate；
    - `bind_prompts=False` → 测试里不想触碰全局 prompt 绑定时用。
    """
    resolved_settings: Settings = (
        settings or getattr(gateway, "settings", None) or Settings()
    )

    resolved_registry = registry if registry is not None else SkillRegistry()
    if registry is None:
        # 与产品侧原来的 `_split` 同形：逗号分隔、去空。放在这里是为了让
        # 「注册表建一次」这件事完整落在装配根，而不是要求每个调用方记得扫。
        for raw in (resolved_settings.tools_skills_dir or "").split(","):
            path = raw.strip()
            if path:
                resolved_registry.discover(path)

    resolved_approvals = approvals if approvals is not None else ApprovalGate()
    resolved_behavior = behavior if behavior is not None else BehaviorMonitor()
    resolved_guardrail = (
        guardrail
        if guardrail is not None
        else GuardrailPipeline(approval=resolved_approvals, behavior=resolved_behavior)
    )
    resolved_session = (
        session_store
        if session_store is not None
        else build_session_store(resolved_settings)
    )
    # W18：断点存储按配置装配。默认 settings.agent_checkpoint_backend="memory"
    # → 与 W17 默认一致；设 "file" 则落 JsonRunStore，进程重启后凭 run_id 续跑。
    # 显式传 checkpoint 仍优先（测试/自定义 PG 实现的注入口）。
    resolved_checkpoint = (
        checkpoint
        if checkpoint is not None
        else build_checkpoint_store(
            resolved_settings.agent_checkpoint_backend,
            directory=resolved_settings.agent_checkpoint_dir,
        )
    )
    # W18：并发配置显式传参优先，否则读环境设置（默认关）。
    resolved_parallel = (
        resolved_settings.agent_parallel_tools
        if parallel_tools is None
        else parallel_tools
    )
    resolved_max_parallel = (
        resolved_settings.agent_max_parallel if max_parallel is None else max_parallel
    )
    # W18：默认建一份空注册表——装配根上它总是一个对象，产品直接 `.register()`
    # 即可；空注册表不派发任何回调，热路径只多一次 `is not None` 判断。
    resolved_hooks = hooks if hooks is not None else HookRegistry()

    versions: dict[str, str] = {}
    if bind_prompts:
        register_prompt_modules(prompt_modules)
        versions = bind_observability()

    agent_runtime = build_agent_runtime(
        gateway,
        reasoner=reasoner,
        clients=clients,
        principal=principal,
        session_store=resolved_session,
        planner_factory=planner_factory,
        approval=resolved_approvals,
        guardrail=resolved_guardrail,
        registry=resolved_registry,
        checkpoint=resolved_checkpoint,
        hooks=resolved_hooks,
        parallel_tools=resolved_parallel,
        max_parallel=resolved_max_parallel,
        recorder=recorder,
    )

    return RuntimeStack(
        settings=resolved_settings,
        gateway=gateway,
        registry=resolved_registry,
        approvals=resolved_approvals,
        behavior=resolved_behavior,
        guardrail=resolved_guardrail,
        session_store=resolved_session,
        checkpoint=resolved_checkpoint,
        hooks=resolved_hooks,
        agent_runtime=agent_runtime,
        prompt_versions=versions,
    )
