"""W16：统一装配根。

红线是「同一个实例」而不是「等价配置」：工具面与 agent 面若各持一份注册表，
外部 Skill 只在一边可见；两个审批门会让同一动作挂两条 pending。
这些都必须用 `is` 断言，不能用内容比较。
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from agent_framework import Settings
from agent_framework.llm import LLMGateway
from agent_framework.runtime import registered_prompt_modules
from agent_framework.server import build_agent_runtime, build_runtime_stack
from agent_framework.session import InMemorySessionStore
from growth_agent.app import create_app
from growth_agent.runtime import ensure_guardrails, ensure_tools
from growth_agent.tools import build_tool_runtime

NO_GATEWAY = cast(LLMGateway, None)

_SKILL_YAML = """\
name: w16_shared_skill
description: W16 装配根共享注册表用的测试 Skill。
mission: 验证注册表只有一个实例；不执行任何真实动作。
principles:
  - 不要编数据
instructions: |
  1. 这是一个只用于身份断言的占位 Skill。
parameters:
  type: object
  properties:
    q:
      type: string
  required: [q]
  additionalProperties: false
entrypoint: workspace.run_command
permissions: [read]
sandbox: subprocess
stages: [research]
done_criteria: []
"""


@pytest.fixture
def workspace() -> Iterator[str]:
    with tempfile.TemporaryDirectory(prefix="af-w16-") as path:
        yield path


def _settings(root: str, *, skills_dir: str = "") -> Settings:
    return Settings(
        tools="governed",
        tools_workspace_root=root,
        tools_skills_dir=skills_dir,
    )


def test_registry_is_shared_between_tool_and_agent(workspace: str) -> None:
    stack = build_runtime_stack(NO_GATEWAY, settings=_settings(workspace), bind_prompts=False)
    tools = build_tool_runtime(stack.settings, stack=stack)

    assert tools.registry is stack.registry
    assert stack.agent_runtime.executor.registry is stack.registry


def test_external_skill_is_visible_to_both_sides(workspace: str) -> None:
    Path(workspace, "w16.yaml").write_text(_SKILL_YAML, encoding="utf-8")
    settings = _settings(workspace, skills_dir=workspace)
    stack = build_runtime_stack(NO_GATEWAY, settings=settings, bind_prompts=False)
    tools = build_tool_runtime(settings, stack=stack)

    from_stack = stack.registry.get("w16_shared_skill")
    assert from_stack is not None
    assert stack.agent_runtime.executor.registry.get("w16_shared_skill") is from_stack
    assert tools.registry.get("w16_shared_skill") is from_stack
    # 装配根扫过一次就够了：工具面再扫一遍会把同名 Skill 记进 errors。
    assert stack.registry.errors == ()


def test_approval_and_behavior_have_one_owner(workspace: str) -> None:
    stack = build_runtime_stack(NO_GATEWAY, settings=_settings(workspace), bind_prompts=False)
    tools = build_tool_runtime(stack.settings, stack=stack)

    assert tools.approvals is stack.approvals
    assert tools.behavior is stack.behavior
    assert stack.agent_runtime.approval is stack.approvals
    assert stack.agent_runtime.guardrail is stack.guardrail
    assert stack.guardrail.behavior is stack.behavior


def test_session_store_is_shared_and_memory_can_be_attached(workspace: str) -> None:
    store = InMemorySessionStore()
    stack = build_runtime_stack(
        NO_GATEWAY,
        settings=_settings(workspace),
        session_store=store,
        bind_prompts=False,
    )

    assert stack.session_store is store
    assert stack.agent_runtime.session_store is store

    sentinel: Any = object()
    stack.attach_memory(sentinel)
    assert stack.memory is sentinel


def test_prompt_modules_registered_at_root(workspace: str) -> None:
    stack = build_runtime_stack(
        NO_GATEWAY,
        settings=_settings(workspace),
        prompt_modules=("agent_framework.observability.semantics",),
    )

    assert "agent_framework.observability.semantics" in registered_prompt_modules()
    # 没有外置资产时是空字典，但字段必须在——缺字段会被误读成"没做 prompt 治理"。
    assert isinstance(stack.prompt_versions, dict)


def test_build_agent_runtime_without_stack_keeps_baseline() -> None:
    runtime = build_agent_runtime(NO_GATEWAY)
    assert runtime.executor.registry is not None
    assert runtime.approval is None
    assert runtime.guardrail is None


async def test_product_app_wires_single_stack(workspace: str) -> None:
    app = create_app(
        gateway=cast(LLMGateway, object()),
        settings=_settings(workspace),
    )
    stack = app.state.stack

    assert app.state.agent_runtime is stack.agent_runtime
    assert app.state.guardrails is stack.guardrail
    assert app.state.session_store is stack.session_store

    tools = await ensure_tools(app)
    assert tools.registry is stack.registry
    assert tools.approvals is stack.approvals
    assert await ensure_guardrails(app) is stack.guardrail
