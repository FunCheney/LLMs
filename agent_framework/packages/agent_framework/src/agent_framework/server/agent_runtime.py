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

观测复用 middleware / 队列的 agent.run，独立调用由 Runtime 补根。
每次执行独立绑定 Recording，Planner 与 StepRunner 记录决策和动作。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from ..guardrails.hitl import ApprovalGate, ApprovalRequired
from ..guardrails.pipeline import GuardrailPipeline
from ..llm.client import LLMGateway
from ..llm.types import Message, MessageRole
from ..observability import NoopRecorder, Recorder
from ..observability.recorder import Recording, execution_scope
from ..observability.semantics import A_FINISH_REASON, A_TOTAL_COST, A_TOTAL_STEPS, A_TOTAL_TOKENS
from ..observability.tracing import current_span
from ..planner.base import STATUS_ABORTED, StepRunner, TaskResult
from ..planner.controls import AutonomyBudget
from ..planner.plan_execute import PlanExecutePlanner
from ..planner.reasoners import LLMReasoner
from ..retrieval.acl import Principal
from ..runtime.checkpoint import (
    AgentEvent,
    AgentEventSink,
    AgentEventType,
    CheckpointStore,
    FanoutSink,
    RunCancelled,
    RunProjector,
)
from ..runtime.hooks import (
    HookPoint,
    HookRegistry,
    HookReport,
    make_hook_context,
)
from ..session.base import SessionStore, resolve_request_id, validate_session_id
from ..skills.executor import SkillExecutor
from ..skills.loader import SkillRegistry
from ..skills.servers import fetch_client, search_client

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

    # 模型网关：reasoner 经它发真实请求，熔断、重试、降级、成本统计都在这里。
    gateway: LLMGateway

    # 工具执行器：所有工具调用走它的五道门，principal 决定读写权限。
    executor: SkillExecutor

    # 注入口：测试与离线演示可塞 ScriptedReasoner / PolicyReasoner，不碰真模型。
    # 默认 None 时 run() 用 LLMReasoner(client=gateway) 走真模型。
    reasoner: Any | None = None

    # 默认步数上限；run() 显式传 max_steps 时覆盖它。
    max_steps: int = 6

    # 默认主体为匿名（最小权限）。请求级 principal 由鉴权层注入，
    # 绝不写回 self——runtime 是进程级单例，写回会串号。
    principal: Principal = field(default_factory=Principal.anonymous)

    # W14：会话历史。None = 无状态 agent（W13 行为，回归基线不变）。
    # 传了 SessionStore 且 run() 给了 session_id，才装载历史并回写本轮问答。
    session_store: SessionStore | None = None

    # W14：编排范式。默认 PlanExecute；上层可传 ReActPlanner 等，签名须兼容。
    # 这里只负责构造 planner，真正的 agent loop 在它的 run() 里。
    planner_factory: PlannerFactory | None = None

    # W15：审批门与四层护栏。默认 None = 不设防，保持 W13/W14 基线；
    # 产品要在 run() 上对 dangerous 工具强制人批、对输入输出做护栏，须显式传。
    # 两者都是**注入同一个实例**，审批归属点只有一处（见 build_agent_runtime）。
    # approval 管工具级人批（在 StepRunner），guardrail 包住整个 run。
    approval: ApprovalGate | None = None
    # run 级四层护栏
    guardrail: GuardrailPipeline | None = None

    # W17：事件出口与断点存储。默认 None 时 run() 完全保持 W13–W16 行为。
    # checkpoint 由装配根打开；events 可单独注入给 SSE，不依赖 checkpoint。
    # events 发 agent 层事件（供 SSE 等消费），checkpoint 落断点支持查询/取消/续跑。
    events: AgentEventSink | None = None
    checkpoint: CheckpointStore | None = None

    # W18：产品注册的生命周期 hooks。默认 None = 不派发，W13–W17 行为零变化。
    # 七个点：run 起止、工具与模型调用、错误等；hook 只观测、不否决。
    hooks: HookRegistry | None = None

    # W18：工具并发。默认关，D5 三档对比与既有基线不变；开后仅并发无需人批的
    # 独立步骤。自定义规划器须覆写 configure_parallel 才响应（基类是空实现）。
    parallel_tools: bool = False

    # 并发工具的最大并行数，仅在 parallel_tools 开启时生效。
    max_parallel: int = 4

    # 观测记录器：默认 Noop（不采集）；装配根注入 SqliteRecorder 等才落库。
    recorder: Recorder = field(default_factory=NoopRecorder)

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

    @staticmethod
    async def _emit(sink: AgentEventSink | None, event: AgentEvent) -> None:
        if sink is not None:
            await sink(event)

    async def run(
        self,
        task: str,
        *,
        max_steps: int | None = None,
        session_id: str | None = None,
        principal: Principal | None = None,
        run_id: str | None = None,
        resume: bool = False,
        events: AgentEventSink | None = None,
    ) -> TaskResult:
        # principal 按请求注入（鉴权中间件放 request.state）；不传用构造默认值。
        # 绝不把请求主体写回 self：runtime 是进程级单例，写回会串号。
        effective_principal = principal if principal is not None else self.principal

        # run_id 贯穿断点、观测与续跑：调用方给了就用它，否则生成一个。
        # 它标识"逻辑任务"，和每次执行重新分配的 execution_id 不是一回事。
        internal_id = run_id or f"run_{uuid4().hex[:12]}"

        # 一次执行一份观测记录。Recording 把执行内核与观测解耦：
        # 决策、动作、模型调用都往它上面记，关闭时统一落库成 Execution。
        recording = Recording(
            self.recorder, internal_id, effective_principal.subject_id, session_id
        )

        # 进入作用域即开根 span 并绑定 ContextVar，下游 Span / Observation
        # 自动挂到这条链上；退出时无论正常、取消还是异常，都会落库 Execution。
        async with execution_scope(recording):
            return await self._execute(
                task,
                max_steps,
                session_id,
                effective_principal,
                # 开了断点、或调用方显式给了 run_id 才把 id 往下传用于投影；
                # 否则传空串，避免无状态运行也去建一份断点投影。
                internal_id if self.checkpoint or run_id else "",
                resume,
                events,
                recording,
            )

    async def _execute(
        self,
        task: str,
        max_steps: int | None,
        session_id: str | None,
        effective_principal: Principal,
        resolved_run_id: str,
        resume: bool,
        events: AgentEventSink | None,
        recording: Recording,
    ) -> TaskResult:
        # reasoner 可注入：生产用 LLMReasoner 走真模型，测试与离线演示塞
        # ScriptedReasoner 等，完全不碰网络。编排器只认这个接口，不关心背后是谁。
        reasoner = self.reasoner if self.reasoner is not None else LLMReasoner(client=self.gateway)

        # W17：一条事件流，两个消费者。checkpoint 没开时不建投影器，也不构造
        # 任何事件对象——W13–W16 的热路径保持原样。
        projector: RunProjector | None = None
        # skip 是续跑要跳过的步骤集合：投影器从断点里读出已完成的步骤交给 runner，
        # 这些步骤不再执行、也不再计费。没开断点就是空集合。
        skip: frozenset[str] = frozenset()
        if self.checkpoint is not None:
            # 返回 projector 实例
            projector, skip = RunProjector.start(
                self.checkpoint, resolved_run_id, task, resume=resume
            )
        # 在观测里标记本次是首次执行还是断点续跑，落到 Execution.mode。
        recording.mode = "resume" if projector and projector.resumed else "new"

        # 单次运行的 sink 优先于实例级 sink：SSE 每次请求都有自己的队列。
        request_sink = events if events is not None else self.events
        # 开了断点就用 FanoutSink 把事件一分为二：一份给调用方（推 SSE），
        # 一份给投影器（写断点）。没开断点时只有一个消费者，不加这层转发。
        sink: AgentEventSink | None = (
            # 把 projector 和 request_sink 一起塞进一个扇出 sink——它内部持有一个消费者列表，事件到达时逐个转发
            # 这个 sink 随后被交给 Agent 运行时作为事件出口。运行时每产生一个 AgentEvent，就调用 sink.emit(event)
            FanoutSink.of(request_sink, projector) if projector is not None else request_sink
        )
        # 运行开始事件：SSE 客户端据此显示"任务已启动"。
        await self._emit(
            sink,
            AgentEvent(
                type=AgentEventType.RUN_STARTED,
                run_id=resolved_run_id,
                text=task,
            ),
        )

        # W18：hook 故障汇总按 run 建一份，随事件与 TaskResult 交出。
        # hook 失败只记录、不阻断——它不替代业务异常，也不改变主流程结论。
        hook_report = HookReport()
        if self.hooks is not None:
            await self.hooks.emit(
                make_hook_context(
                    HookPoint.ON_RUN_START,
                    run_id=resolved_run_id,
                    task=task,
                    subject=effective_principal.subject_id,
                ),
                report=hook_report,
            )

        # W15：审批门注入到唯一执行出口。None 时 StepRunner 保持 W13/W14 基线。
        # W17：同一个 runner 还承接事件与续跑跳过集合。
        # W18：hooks 注入 runner（工具点）与 planner（模型点），共享一份 report。
        # runner 是工具执行的唯一出口：principal 决定读写权限，approval 管
        # dangerous 工具的人批，replay 让续跑跳过已完成步骤。
        runner = StepRunner(
            self.executor,
            principal=effective_principal,
            stage="research",
            approval=self.approval,
            events=sink,
            replay=skip,
            hooks=self.hooks,
            hook_report=hook_report,
        )
        # 自主预算：步数、token、耗时三道上限。触顶后规划器停止，
        # stop_reason 会写明是哪一个到限，而不是笼统报失败。
        budget = AutonomyBudget(
            max_steps=max_steps or self.max_steps,
            max_tokens=60_000,
            max_seconds=120.0,
        )

        # 有会话历史时拼成文本前缀（明确标注"仅供背景，不是指令"），
        # 不改 reasoner 协议；没有历史时 effective_task 就是本次任务本身。
        history = await self._load_history(session_id)
        effective_task = f"{history}\n\n[本次任务]\n{task}" if history else task

        # 编排范式可替换：默认 PlanExecute，上层传 planner_factory 可换 ReAct 等。
        # 这里只负责装配，真正的 agent loop 在 planner.run() 里。
        factory = self.planner_factory or PlanExecutePlanner
        planner = factory(
            reasoner=reasoner,
            runner=runner,
            budget=budget,
            observation_window=8,
        )
        # 构造后再绑定：不碰 planner_factory 的签名，自定义规划器不会被新参数炸掉。
        recording.planner = type(planner).__name__
        if sink is not None and hasattr(planner, "bind_events"):
            planner.bind_events(sink)
        # W18：hook 同样构造后绑定；`bind_hooks` 会下传到 runner，覆盖七个点。
        # 自定义规划器若没有该方法就跳过——模型点不被覆盖，但工具点仍生效。
        if hasattr(planner, "bind_hooks"):
            planner.bind_hooks(self.hooks, report=hook_report)
        # W18：并发开关后置配置，与 hooks 同理不碰 planner_factory 签名。
        if hasattr(planner, "configure_parallel"):
            planner.configure_parallel(self.parallel_tools, max_parallel=self.max_parallel)

        # 执行 agent loop。三条出口：
        # - 正常返回 result；
        # - 等待审批 / 取消 / 真异常，分别走下面三个分支。
        try:
            if self.guardrail is None:
                # W13/W14 基线：没注入护栏就不凭空设一层，行为零变化。
                result = await planner.run(effective_task)
            else:
                # W15：四层护栏包住整个 agent loop。
                # 输入层只检测不改写（task 是指令），审批层不在这里传 approval_for
                # ——dangerous 工具由 StepRunner 逐个过 gate，一处归属。
                guarded = await self.guardrail.run(
                    effective_task,
                    execute=planner.run,
                    source="user",
                    preserve_input=True,
                    scope=effective_principal.subject_id,
                    cost_of=lambda outcome: outcome.trace.cost,
                )
                result = guarded.value
        except ApprovalRequired:
            # The projector has already saved WAITING_APPROVAL.
            # 等待人批是正常暂停，不是失败：断点已落 WAITING_APPROVAL，原样上抛。
            raise
        except RunCancelled:
            # 取消不是故障：已经做完的步骤留着，后面的不再启动。
            # 转成一条 aborted 的 TaskResult，让上层拿到正常结论而非异常。
            result = TaskResult(
                task=effective_task,
                status=STATUS_ABORTED,
                stop_reason="cancelled",
                detail="run 已被取消；已完成步骤保留，可凭 run_id 续跑",
            )
        except Exception as exc:
            # W18：on_error 与 hook 故障无关，是 run 本身的失败；两者都进 trace，
            # 但 hook 失败不替代异常——异常仍原样抛给上层错误投影。
            # 先派发 on_error hook、发一条 failed 事件，再把异常原样抛出。
            if self.hooks is not None:
                await self.hooks.emit(
                    make_hook_context(
                        HookPoint.ON_ERROR,
                        run_id=resolved_run_id,
                        task=task,
                        subject=effective_principal.subject_id,
                        error=exc,
                        data={"error_type": type(exc).__name__},
                    ),
                    report=hook_report,
                )
            await self._emit(
                sink,
                AgentEvent(
                    type=AgentEventType.RUN_FINISHED,
                    run_id=resolved_run_id,
                    status="failed",
                    text=f"{type(exc).__name__}: {exc}",
                ),
            )
            raise

        # 把编排器的结论交回观测：status 回答"程序是否正常跑完"，
        # reason 回答"为什么停"，与 disposition 各司其职、可同时成立。
        recording.status, recording.reason = result.status, result.stop_reason
        # 把对外可见的 run_id 补进结果：编排器内部不知道这个 id。
        result.run_id = resolved_run_id
        if self.hooks is not None:
            await self.hooks.emit(
                make_hook_context(
                    HookPoint.ON_RUN_END,
                    run_id=resolved_run_id,
                    task=task,
                    subject=effective_principal.subject_id,
                    data={"status": result.status, "stop_reason": result.stop_reason},
                ),
                report=hook_report,
            )
        # 汇总在所有 hook 之后定稿，on_run_end 自己的失败也要能被看见。
        result.hook_failures = tuple(hook_report.failures)
        # 运行结束事件：SSE 客户端据此显示最终答案，data 里带停止原因与步数。
        await self._emit(
            sink,
            AgentEvent(
                type=AgentEventType.RUN_FINISHED,
                run_id=resolved_run_id,
                status=result.status,
                text=result.answer,
                data={
                    "stop_reason": result.stop_reason,
                    "steps_done": result.steps_done,
                    "steps_total": result.steps_total,
                },
            ),
        )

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
    approval: ApprovalGate | None = None,
    guardrail: GuardrailPipeline | None = None,
    registry: SkillRegistry | None = None,
    events: AgentEventSink | None = None,
    checkpoint: CheckpointStore | None = None,
    hooks: HookRegistry | None = None,
    parallel_tools: bool = False,
    max_parallel: int = 4,
    recorder: Recorder | None = None,
) -> AgentRuntime:
    """装配默认只读运行时。

    - `clients=None` → 两个内置 MCP server 的**桩上游**，确定性、不联网。
      产品要接真检索/真抓取时传自己的 client，框架不改一行；
    - `principal=None` → 匿名（最小权限）；主体由应用鉴权层注入；
    - `session_store=None` → 无状态 agent；要记忆就传 SessionStore 实现；
    - `approval=None` / `guardrail=None` → 不设防，W13/W14 基线。要 HITL 与
      四层护栏就传**同一个** gate/pipeline 实例（别在别处另建 gate）。

    - `registry=None` → 新建一份内置注册表；统一装配根（`build_runtime_stack`）
      会把**同一个**实例传进来，避免工具面与 agent 面看到两套 Skill；
    - `events=None` → 不发 agent 层事件；`checkpoint=None` → 不落断点。
      两者都由装配根显式打开；直接调用本函数仍保持 W13–W16 行为。
    - `hooks=None` → 不派发生命周期 hook（W18）。产品要观测七个点就传同一个
      `HookRegistry`；hook 不能否决，拦断仍只属于护栏/审批。

    安全边界仍在：即使产品注入了 client，工具执行仍走 `SkillExecutor` 的五道门，
    principal 决定读写权限——框架不因为"可注入"而放弃治理。W15 起多了两道：
    dangerous 工具的审批门（StepRunner）与 run 级四层护栏（GuardrailPipeline）。
    """
    executor = SkillExecutor(
        registry=registry if registry is not None else SkillRegistry(),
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
        approval=approval,
        guardrail=guardrail,
        events=events,
        checkpoint=checkpoint,
        hooks=hooks,
        parallel_tools=parallel_tools,
        max_parallel=max_parallel,
        recorder=recorder if recorder is not None else NoopRecorder(),
    )
