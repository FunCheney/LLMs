"""不可变观测事件。

`Observation` 与 `SpanEvent` 的区别必须说清楚：

- `SpanEvent` 是 **Span 上的时间点标记**，跟着 Span 一起被采样、丢弃、导出。
  它是链路视角，回答"这次操作内部什么时候发生了什么"。
- `Observation` 是 **执行内的不可变事实**，按发生顺序编号，不参与 Trace 采样。
  它是行为视角，回答"这次执行实际经历了什么"。

即使整条 Trace 被尾部采样丢掉，Observation 仍然在——这是"关闭采样仍可查轨迹"
的前提。两者不能合并，也不能互相推导。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import uuid4

__all__ = ["Observation"]


@dataclass(frozen=True, slots=True)
class Observation:
    """执行内的一条不可变事实。

    `seq` 是执行内序号，与 `Run.events.seq` **独立**：一条 AgentEvent 可能生成
    零条或多条 Observation，不能假设两者序号相等。

    `event_id` 全局唯一，供写入端幂等去重——重复投递且内容一致时忽略。
    """

    seq: int
    kind: str
    at: datetime
    node_id: str = ""
    action_id: str = ""
    status: str = ""
    event_id: str = field(default_factory=lambda: uuid4().hex)
    version: int = 1
