"""目标态记忆运行时装配（docs/w7/design/memory_long-09.md + memory_short-10.md 的落地点）。

把 `schema` / `versioned` / `short_term` / `compaction` 四个模块串成一个可直接
使用的对象。为什么要单独一层装配：

- 六个模块各自可测，但用户要的是"给我一个能用的记忆系统"。装配层负责把
  存储实现、策略、counter、summarizer 注入进去，屏蔽构造细节。
- 与精简版 `growth_agent.memory.build_memory_runtime` **并列而非替代**。精简版
  走单表 PgVectorMemoryStore + WorkingMemory，支撑现有回答链路与 1471 条回归；
  目标态走六表 MemoryStoreV2 + 事件日志。切换到目标态需要 PG 六表实现和迁移
  （见 migrations.py），属于 apps 层的显式决策，不是框架能悄悄做的——所以在
  这里提供零配置的**内存版**（能跑、能演示、能测），生产版由调用方注入 store。

零外部依赖：内存版不连库、不调 LLM；summarizer/counter 都可注入。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from ..llm.types import Message
from .compaction import TokenCounter, before_model_call
from .schema import MemoryKind, MemoryResult, MemoryScope
from .short_term import InMemoryShortTermStores, ShortTermMemory
from .versioned import Candidate, InMemoryMemoryStoreV2, VersionedMemory

__all__ = [
    "TargetMemoryRuntime",
    "build_in_memory_target_runtime",
]


@runtime_checkable
class _Summarizer(Protocol):
    """结构化摘要器协议。生产用 cheap 档 LLM 实现，测试注入假函数。"""

    async def __call__(self, previous: Any, events: Sequence[Any]) -> Any: ...


class TargetMemoryRuntime:
    """目标态记忆运行时。长期与短期两条链路共用一个入口。"""

    def __init__(
        self,
        *,
        versioned: VersionedMemory,
        short_term: ShortTermMemory,
        counter: TokenCounter | None = None,
        summarizer: _Summarizer | None = None,
        closer: Any = None,
    ) -> None:
        self.versioned = versioned
        self.short_term = short_term
        self._counter = counter
        self._summarizer = summarizer
        self._closer = closer

    # -- 长期记忆：两类写入入口 + 三条读取路径 ---------------------------- #

    async def remember(
        self, scope: MemoryScope, content: str, *, predicate: str = "user_preference"
    ) -> Any:
        """显式"记住 X"：走 remember_explicitly（user_statement + 显式确认）。"""
        return await self.versioned.remember_explicitly(
            content, scope=scope, predicate=predicate
        )

    async def propose(
        self, source_id: str, candidates: Sequence[Candidate]
    ) -> tuple[Any, ...]:
        """从来源自动提取：候选 → 校验 → 生效。"""
        return await self.versioned.propose_from_source(source_id, candidates)

    async def recall(
        self, query: str, *, scope: MemoryScope, k: int = 3
    ) -> tuple[MemoryResult, ...]:
        """经验检索：混合召回 + 回主库复核 + 预算返回。"""
        return await self.versioned.recall(query, scope=scope, k=k)

    async def resident(
        self, scope: MemoryScope, keys: Sequence[tuple[str, str, MemoryKind]]
    ) -> tuple[MemoryResult, ...]:
        """常驻读取：少量高频偏好与关键约束。"""
        return await self.versioned.read_resident(scope, keys)

    async def attribute(
        self, scope: MemoryScope, *, subject: str, predicate: str
    ) -> MemoryResult | None:
        """属性查询：当前数据库、某项决策。"""
        return await self.versioned.query_attribute(
            scope, subject=subject, predicate=predicate
        )

    # -- 短期记忆：保存五类时机 + 模型调用前组装 -------------------------- #

    async def save_user_turn(
        self, task_key: tuple[str, str, str], message: Message, **kwargs: Any
    ) -> bool:
        return await self.short_term.on_user_message(task_key, message, **kwargs)

    async def prepare_messages(
        self,
        task_key: tuple[str, str, str],
        current_message: Message,
        *,
        input_budget: int,
        tools: Sequence[dict[str, Any]] = (),
        on_compact: Any = None,
    ) -> list[Message]:
        """
        answer.py:230-240 在 memory == "governed" 时：

            memory.recall_for_query(question) → 长期记忆召回
            memory.session_view(session_id) → MemoryRuntime.session_view()
                （memory.py:368-375）→ target.context_material()
                + build_messages_from_material()，只做视图拼接，不计数、不压缩
            _build_messages()（answer.py:279-345）把历史、记忆、资料转成
                ContextItem，由 context/allocate() 做五槽预算裁剪 → gateway.chat()
            回答后 answer.py:260-263 调 record_turn() 落地事件
                （只记用户轮和最终回答，工具调用/检查点/恢复这几个时机也没接）
        模型调用前：读三件套 → 计数 → 压缩/回读 → 返回消息。

        超预算且无法压缩时抛 `ContextBudgetExceeded`——明确返回容量问题，
        不悄悄删当前用户要求（memory_short-10.md §8 的红线）。
        """
        return await before_model_call(
            self.short_term,
            task_key,
            input_budget=input_budget,
            current_message=current_message,
            tools=tools,
            counter=self._counter,
            summarizer=self._summarizer,
            on_compact=on_compact,
        )

    # -- 接入设计文档的 7 个时机（memory_apply-11.md） ----------------------- #
    # 之前只暴露了 save_user_turn / prepare_messages 两个门面，工具调用、
    # 工具结果、最终回答、检查点、恢复执行这五个时机只在 ShortTermMemory 上。
    # 生产链路要"直接调用新系统"，必须能在 runtime 层完成全部接入。

    async def on_tool_call(self, task_key: tuple[str, str, str], message: Message) -> bool:
        """模型生成工具调用：记录意图与参数。"""
        return await self.short_term.on_tool_call(task_key, message)

    async def on_tool_result(self, task_key: tuple[str, str, str], message: Message) -> bool:
        """工具返回：记录结果。"""
        return await self.short_term.on_tool_result(task_key, message)

    async def on_final_answer(
        self,
        task_key: tuple[str, str, str],
        message: Message,
        *,
        completed: Sequence[str] = (),
        next_action: str | None = None,
    ) -> bool:
        """模型生成最终回答：记录回答并更新任务状态。"""
        return await self.short_term.on_final_answer(
            task_key, message, completed=completed, next_action=next_action
        )

    async def checkpoint(
        self,
        task_key: tuple[str, str, str],
        *,
        thread_id: str,
        next_node: str,
        state_applied_seq: int,
        pending_calls: Sequence[str] = (),
    ) -> Any:
        """关键步骤完成：保存版本化检查点。"""
        return await self.short_term.checkpoint(
            task_key,
            thread_id=thread_id,
            next_node=next_node,
            state_applied_seq=state_applied_seq,
            pending_calls=pending_calls,
        )

    async def resume(self, task_key: tuple[str, str, str]) -> tuple[Any, ...]:
        """请求开始：恢复任务状态（只读 state_applied_seq 之后的事件）。"""
        return await self.short_term.resume(task_key)

    async def context_material(self, task_key: tuple[str, str, str]) -> Any:
        """模型调用前：读取 state + summary + 摘要之后的完整交互。"""
        return await self.short_term.read_context_material(task_key)

    # -- 长期记忆的运维门面 ---------------------------------------------- #

    async def add_source(self, source: Any) -> None:
        """登记来源（自动提取候选的前置步骤）。"""
        await self.versioned.add_source(source)

    async def forget(self, memory_id: str, *, mode: str = "soft") -> bool:
        """遗忘：soft=退出召回；hard=清理并按 mode 处理派生影响。"""
        return await self.versioned.delete(memory_id, mode=mode)

    async def list_memories(self, *, scope: MemoryScope | None = None) -> tuple[Any, ...]:
        """运维：列出记忆身份。"""
        return await self.versioned.list_identities(scope=scope)

    def close(self) -> None:
        """释放注入的存储资源（PG 连接/线程池）。内存版无需释放。"""
        if self._closer is not None:
            self._closer()


def build_in_memory_target_runtime(
    *,
    counter: TokenCounter | None = None,
    summarizer: _Summarizer | None = None,
) -> TargetMemoryRuntime:
    """零配置内存版：不连库、不调 LLM，用于演练、测试与本地体验。

    生产接入：调用方实现 `MemoryStoreV2`（PG 六表，DDL 见 migrations.py）和
    短期四存储协议，然后直接构造 `TargetMemoryRuntime(...)`，本工厂不变。

    TargetMemoryRuntime
        │
        ├── ShortTermMemory
        │       ├── TaskState
        │       ├── EventLog
        │       ├── Summary
        │       └── Checkpoint
        │
        └── VersionedMemory
                ├── Semantic Memory
                ├── Episodic Memory
                ├── Procedural Memory
                ├── Source / Evidence
                ├── Revision
                └── Derivation
    """
    long_store = InMemoryMemoryStoreV2()
    short_stores = InMemoryShortTermStores.create()
    return TargetMemoryRuntime(
        versioned=VersionedMemory(long_store),
        short_term=ShortTermMemory(
            state_store=short_stores.state,
            event_log=short_stores.events,
            summary_store=short_stores.summaries,
            checkpoint_store=short_stores.checkpoints,
        ),
        counter=counter,
        summarizer=summarizer,
    )
