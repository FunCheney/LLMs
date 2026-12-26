from contextvars import ContextVar
from dataclasses import dataclass, field
from contextlib import contextmanager
import asyncio


@dataclass(frozen=True)
class ExecutionScope:
    action_id: str
    step_id: str | None = None
    run_id: str | None = None


# 全局只有一个 ContextVar，存“当前作用域”
_current_scope: ContextVar[ExecutionScope | None] = ContextVar(
    "current_scope", default=None
)


def current_scope() -> ExecutionScope | None:
    return _current_scope.get()


@contextmanager
def execution_scope(action_id: str, step_id: str | None = None, run_id: str | None = None):
    """进入作用域：设置 ContextVar；退出时恢复原值。"""
    scope = ExecutionScope(action_id=action_id, step_id=step_id, run_id=run_id)
    token = _current_scope.set(scope)
    print(f"execution_scope into {action_id}")
    try:
        yield scope
    finally:
        print(f"execution_scope finally {action_id}")
        _current_scope.reset(token)   # 关键：恢复进入前的值




async def tool_call(tool_name: str):
    # 深层代码不需要参数，直接拿当前作用域
    scope = current_scope()
    print(f"[{scope.action_id}] 开始调用工具 {tool_name}")
    await asyncio.sleep(0.01)
    print(f"[{scope.action_id}] 工具 {tool_name} 完成")


async def handle_action(action_id: str):
    with execution_scope(action_id=action_id, run_id="run-1"):
        await tool_call("search")
        await tool_call("fetch")


async def main():
    # 两个 action 并发跑，作用域互不干扰
    await asyncio.gather(
        handle_action("action-A"),
        handle_action("action-B"),
    )


asyncio.run(main())