"""Plan-and-Execute：先出计划，再逐步执行，失败才重规划（W9 D1 主范式）。

为什么是主范式：capstone 只有"深度调研"这一格真的需要自主性（搜什么取决于
搜到啥），而它的失败模式是"漏了某个子问题"或"同一个子问题搜了三遍"。
先出计划恰好能把"要做哪几件事"变成可检查、可去重、可断言的清单；
纯 ReAct 的下一步完全由上一句观察决定，没人能回答"这个任务还差什么"。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from ..observability import Scope, bind_checkpoint, current_checkpoint_id, current_trace_id
from ..observability.recorder import DecisionNode, decision_span, dispatch
from ..observability.semantics import (
    A_CHECKPOINT_ID,
    A_FINISH_REASON,
    A_STEP_INDEX,
    step_name,
)
from .base import (
    STATUS_ABORTED,
    STATUS_COMPLETED,
    STATUS_PARTIAL,
    Decision,
    Plan,
    PlannerBase,
    PlanStep,
    Reasoner,
    StepRecord,
    StepRunner,
    StepStatus,
    TaskResult,
)
from .controls import AutonomyBudget, StopReason

__all__ = ["PlanExecutePlanner"]


class PlanExecutePlanner(PlannerBase):
    """计划 → 逐步执行 → 失败重规划 → 成文。"""

    name = "plan_execute"

    def configure_parallel(self, enabled: bool, *, max_parallel: int = 4) -> None:
        self._parallel_tools = bool(enabled)
        self._max_parallel = max(1, max_parallel)

    def __init__(
        self,
        *,
        reasoner: Reasoner,
        runner: StepRunner,
        budget: AutonomyBudget | None = None,
        clock: Any = None,
        observation_window: int = 8,
        parallel_tools: bool = False,
        max_parallel: int = 4,
    ) -> None:
        # W18：并发默认关——D5 三档对比与既有基线保持逐字一致。
        # 打开后只对"同批 ready 且不需人批"的步骤并发，HITL 语义不打折。
        self.configure_parallel(parallel_tools, max_parallel=max_parallel)
        kwargs: dict[str, Any] = {
            "reasoner": reasoner,
            "runner": runner,
            "budget": budget,
            "observation_window": observation_window,
        }
        if clock is not None:
            kwargs["clock"] = clock
        super().__init__(**kwargs)

    async def run(self, task: str) -> TaskResult:
        # 让模型产出初始计划 Plan
        plan = await self._propose(task, max_steps=self._budget.max_steps)
        self._trace.plan_fingerprints.append(plan.fingerprint)
        # 见过的计划指纹。同一份计划被重提 ≥2 次 = 在原地打转，
        # 这时继续跑只会重复同样的失败，区别只是多花几倍钱。
        seen_plans = {plan.fingerprint: 1}

        answers: list[str] = []

        while True:
            # 预算/取消等外部停止信号
            stop = self._check_continue()
            if stop is not None:
                return self._partial(task, stop, plan, answers, steps_total=len(plan.steps))

            # 全部完成 → break
            if plan.is_finished():
                break

            ready = plan.ready_steps()
            # 依赖已满足、可执行的步骤
            if not ready:
                # 还有 pending 但依赖永远不满足（依赖成环、或指向不存在的 id）。
                # 这不是"再等等就好"，是计划本身坏了——必须说出来，不能当成功。
                return self._result(
                    task=task,
                    status=STATUS_ABORTED,
                    reason=StopReason.ERROR,
                    answer="\n".join(answers),
                    detail=(
                        "计划卡死：没有可执行步骤，但仍有 "
                        f"{len([s for s in plan.steps if s.status is StepStatus.PENDING])} 步未完成"
                        "（检查依赖是否成环或指向不存在的步骤）"
                    ),
                    steps_total=len(plan.steps),
                )

            # W18：把"一次一步"泛化成"一次一批"。默认 parallel_tools=False 时
            # 批次恒为 1，下面的循环与原来的单步路径逐字等价（D5 基线不变）。
            batch = self._select_batch(plan, ready)

            # 决策阶段：串行问模型，保住 turn 序号、hook 顺序与 span 语义。
            # 真正并发的是工具执行——网络/检索 IO 才是延迟大头，模型决策并发
            # 只会让 trace 顺序变成非确定，收益却很小。
            batch_id = f"batch-{self._trace.turns + 1}"
            decided: list[tuple[PlanStep, Decision, Scope | None, str]] = []
            # 决策阶段(串行):对 batch 里每步问模型 _ask_next
            for step in batch:
                plan = plan.with_status(step.id, StepStatus.RUNNING)
                self._trace.turns += 1
                bind_checkpoint(f"{current_trace_id() or 'trace'}:{self._trace.turns}")
                node = DecisionNode(
                    "next_action",
                    turn=self._trace.turns,
                    step=step.id,
                    revision=self._trace.replans + 1,
                    batch=batch_id,
                )
                async with decision_span(
                    node,
                    step_name(self._trace.turns),
                    **{
                        A_STEP_INDEX: self._trace.turns,
                        A_CHECKPOINT_ID: current_checkpoint_id(),
                        A_FINISH_REASON: "completed",
                    },
                ):
                    decision = await self._ask_next(
                        self._state(task=task, step=step, done_goals=_done_goals(plan))
                    )
                    node.finish(decision.kind, tool=decision.tool if not decision.is_finish else "")
                    self._meter.charge_tokens(decision.tokens)
                    self._trace.tokens += decision.tokens
                    # finish → 记答案、标记 DONE
                    if decision.is_finish:
                        if decision.text.strip():
                            answers.append(decision.text.strip())
                        plan = plan.with_status(step.id, StepStatus.DONE)
                    else:
                        # 进 decided 列表(待执行)
                        decided.append((step, decision, node.action, current_checkpoint_id()))

            if not decided:
                continue

            async def execute_one(
                item: tuple[PlanStep, Decision, Scope | None, str],
            ) -> StepRecord:
                selected, choice, scope, checkpoint = item
                # 调用 dispatch 方法
                with dispatch(scope, checkpoint):
                    # 执行 async def action_span(tool, step)
                    return await self.runner.run(choice, step_id=selected.id)

            can_parallel = len(decided) > 1 and all(
                not self.runner.requires_human(item[1].tool) for item in decided
            )
            if can_parallel:
                records = await self._run_batch([execute_one(item) for item in decided])
            else:
                records = [await execute_one(item) for item in decided]

            # Commit in plan order even if tools finished in reverse.
            failed: tuple[PlanStep, StepRecord] | None = None
            for (step, _, _, _), record in zip(decided, records, strict=True):
                self._record(record)
                if record.status == "ok":
                    plan = plan.with_status(step.id, StepStatus.DONE)
                    continue
                plan = plan.with_status(step.id, StepStatus.FAILED)
                # 一批里多步失败只按第一个重规划：重规划的输入是整份 plan，
                # 对第一个失败步重规划已经覆盖其余失败步的状态。
                if failed is None:
                    failed = (step, record)

            if failed is None:
                continue

            step, record = failed
            # -- 失败：重规划（与单步路径同一套判据） --------------------------- #
            if self._meter.replans_exhausted():
                return self._partial(
                    task,
                    StopReason.MAX_REPLANS,
                    plan,
                    answers,
                    detail=(
                        f"步骤 {step.id} 失败（{record.code or record.status}），"
                        f"已重规划 {self._meter.replans} 次达上限"
                    ),
                )

            self._meter.count_replan()
            self._trace.replans += 1
            fresh = await self._replan(plan, step)
            merged = _merge_replan(plan, fresh)
            self._trace.plan_fingerprints.append(merged.fingerprint)

            seen_plans[merged.fingerprint] = seen_plans.get(merged.fingerprint, 0) + 1
            # 阈值是 2：原计划算第一次提交，重规划又给出同一份就是第二次。
            # 阈值 3 看起来"更宽容"，实际会让第二次重复的那一轮**真的执行**，
            # 于是同一个失败被花两遍钱——而它的指纹早就告诉我们不会有新结果。
            if seen_plans[merged.fingerprint] >= 2:
                return self._partial(
                    task,
                    StopReason.PLAN_LOOP,
                    merged,
                    answers,
                    detail=(
                        f"重规划产出的计划与前次相同（指纹 {merged.fingerprint}），"
                        "判定为原地打转，中止"
                    ),
                )
            plan = merged

        # -- 成文 -------------------------------------------------------------- #
        composed = await self._compose(task=task, done_goals=_done_goals(plan))
        if composed.text.strip():
            answers.append(composed.text.strip())

        return self._result(
            task=task,
            status=STATUS_COMPLETED,
            reason=StopReason.COMPLETED,
            answer="\n".join(answers),
            steps_total=len(plan.steps),
        )

    def _select_batch(self, plan: Plan, ready: Sequence[PlanStep]) -> list[PlanStep]:
        """挑出本轮要跑的步骤（W18）。

        `ready` 里的步骤彼此无依赖（`ready_steps()` 已保证），所以默认串行时取
        第一个即可；开并发时取一批，但受两个硬约束：

        1. **预算**：并发 N 步就是 N 个 step，`BudgetMeter` 按 N 扣。预留不足会
           让"以为还有额度"的批次把预算冲爆——所以按 `max_steps - steps` 截断，
           至少留 1 步，避免 `parallel_tools=True` 时一步都跑不了。
        2. **上限**：`max_parallel` 封顶并发度，防止一次把检索后端打满。

        注意这里**不**按 `requires_human` 过滤：人批判定在决策之后（要看模型
        实际选的工具，而不只是计划里建议的），放在执行阶段判断才准确。若批次里
        有一步要人批，执行阶段会整批退回串行。
        """
        if not self._parallel_tools or len(ready) <= 1:
            return [ready[0]] if ready else []
        room = max(1, self._budget.max_steps - self._meter.steps)
        size = min(len(ready), room, self._max_parallel)
        return list(ready[:size])

    def _partial(
        self,
        task: str,
        reason: StopReason,
        plan: Plan,
        answers: Sequence[str],
        *,
        detail: str = "",
        steps_total: int = 0,
    ) -> TaskResult:
        """超限中止。

        **必须交出已经拿到的部分结果**：调研的价值在于"拿到 4/5 的答案"，
        全有全无是最差的产品决策（W2 的 workflow 缝里已经写过同一条）。
        但同时 status 不能是 completed——否则"没做完"会被下游当成"做完了"。
        """

        return self._result(
            task=task,
            status=STATUS_PARTIAL,
            reason=reason,
            answer="\n".join(answers),
            detail=detail or f"预算中止：{reason.value}",
            steps_total=steps_total or len(plan.steps),
        )


def _done_goals(plan: Plan) -> tuple[str, ...]:
    return tuple(step.goal for step in plan.steps if step.status is StepStatus.DONE)


def _merge_replan(old: Plan, fresh: Plan) -> Plan:
    """把重规划结果里"已经做完的步骤"标回 done。

    这一步不做的话，重规划会把**已产生副作用的步骤重跑一遍**——W8 的幂等键
    能挡住完全相同的调用，但重规划往往会微调参数（换个 query），
    幂等键就变了，于是真的执行第二次。这是"重规划"最隐蔽的成本。

    匹配用 `id` 而不是 `goal`：id 是计划的身份，goal 是自然语言，模型重写一遍
    就会不一样。
    """

    done_ids = {
        step.id for step in old.steps if step.status in {StepStatus.DONE, StepStatus.SKIPPED}
    }
    steps: list[PlanStep] = []
    for step in fresh.steps:
        if step.id in done_ids:
            steps.append(replace(step, status=StepStatus.DONE))
        else:
            steps.append(step)
    return Plan(task=fresh.task, steps=steps, budget_tokens=fresh.budget_tokens)
