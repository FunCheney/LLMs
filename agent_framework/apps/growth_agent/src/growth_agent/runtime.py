"""检索运行时的装配与惰性就绪（W6）。

为什么要惰性：`build_runtime` 会加载 bge-m3（本机 18–20 秒）。放进 lifespan 意味着
容器启动要等 20 秒才通过 healthcheck，而 healthcheck 的 start_period 只有 10 秒
（见 ops/docker-compose.yml）——部署会直接失败。所以**启动只装配 LLM 网关，
检索在第一个 `/v1/answer` 请求时加载**，代价明确写在 RUNBOOK 里：
上线后打一次预热请求，别让第一个真实用户吃冷启动。

为什么不做后台预热任务：一个只在 lifespan 里 create_task 的预热，会在
测试、CLI、多 worker 场景下各起一份，而失败信息只留在后台任务的异常里
（没人看得到）。惰性加载 + 显式预热请求的可观测性更好。

失败语义：模型/索引不可用时抛 `ConfigError`（框架的 CONFIG_ERROR → 500），
**不是**返回"没检索到资料"。后者会把环境问题归因成语料缺失——W4 playbook 里
那条最贵的误判。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from agent_framework import ConfigError, Settings
from agent_framework.llm import LLMGateway
from fastapi import FastAPI

from growth_agent.answer import KnowledgeAnswerer


def _build_answerer_blocking(settings: Settings, gateway: LLMGateway) -> tuple[Any, Any, Any]:
    """同步部分：加载模型、装配流水线与记忆。放在线程里调用，别占事件循环。

    `build_runtime` 内部先 `create_base_retriever`（加载 bge-m3），
    再把 Settings 翻译成 pipeline 参数——两件事都在这里，且只在这里。
    记忆运行时（MEMORY=governed 时）复用检索链路已加载的 bge-m3
    embedder，不再加载第二份模型。
    """

    from growth_agent.rag import build_runtime

    rag_runtime = build_runtime(settings)

    memory_runtime = None
    if settings.memory == "governed":
        # 复用 dense 检索器的 embedder（bge-m3 已经加载过一次）。
        # sparse 模式没有 embedder：记忆链路降级关闭并打 WARNING。
        embedder = getattr(getattr(rag_runtime.retriever, "_inner", None), "embedder", None)
        if embedder is None:
            import logging

            logging.getLogger(__name__).warning(
                "memory.governed 请求了记忆，但当前检索模式没有 embedder"
                "（sparse/BM25 不加载模型）。记忆链路保持关闭；"
                "要启用请设 RETRIEVAL_MODE=dense。"
            )
        else:
            from growth_agent.memory import build_memory_runtime

            try:
                memory_runtime = build_memory_runtime(settings, gateway, embedder=embedder)
            except Exception:  # noqa: BLE001 - 记忆装配失败不挡回答链路
                logging.getLogger(__name__).warning(
                    "memory 运行时装配失败，回答链路按 MEMORY=off 运行", exc_info=True
                )

    answerer = KnowledgeAnswerer(
        rag_runtime.pipeline, gateway, settings=settings, memory=memory_runtime
    )
    return rag_runtime, answerer, memory_runtime


async def ensure_answerer(app: FastAPI) -> KnowledgeAnswerer:
    """拿到（必要时构造）回答器。并发首请求只会加载一次。"""

    existing = getattr(app.state, "answerer", None)
    if isinstance(existing, KnowledgeAnswerer):
        return existing

    lock: asyncio.Lock = app.state.rag_lock
    async with lock:
        # 拿到锁后再查一遍：等锁期间别的请求可能已经建好了。
        existing = getattr(app.state, "answerer", None)
        if isinstance(existing, KnowledgeAnswerer):
            return existing

        settings: Settings = app.state.settings
        gateway: LLMGateway = app.state.gateway
        try:
            rag_runtime, answerer, memory_runtime = await asyncio.to_thread(
                _build_answerer_blocking, settings, gateway
            )
        except ImportError as exc:
            raise ConfigError(
                "检索链路加载失败：当前环境没有本地模型（torch / sentence-transformers）。"
                "执行 `uv sync --extra local`，或设 RETRIEVAL_MODE=sparse 只走 BM25。"
                f"原始错误：{exc}"
            ) from exc
        except FileNotFoundError as exc:
            raise ConfigError(
                f"检索链路加载失败：{exc} 设 RAG_ROOT 指向 rag_mvp 仓库根后重试。"
            ) from exc

        app.state.rag = rag_runtime
        app.state.answerer = answerer
        app.state.memory = memory_runtime
        # W16：记忆也是惰性组件，建好后登记到装配根的单一槽位。
        stack = getattr(app.state, "stack", None)
        if stack is not None:
            stack.attach_memory(memory_runtime)
        return answerer


async def ensure_memory(app: FastAPI) -> Any:
    """拿到记忆运行时（必要时先装配整条回答链路，因为 embedder 在它里面）。

    记忆未开启（MEMORY != governed 或 sparse 无 embedder）时抛
    ConfigError：`/v1/memory` 是运维入口，"静默空结果"会掩盖"没开"。
    """
    memory_runtime = getattr(app.state, "memory", None)
    if memory_runtime is not None:
        return memory_runtime

    await ensure_answerer(app)
    memory_runtime = getattr(app.state, "memory", None)
    if memory_runtime is None:
        settings: Settings = app.state.settings
        raise ConfigError(
            f"记忆未开启（MEMORY={settings.memory}）。要启用设 MEMORY=governed，"
            f"且需要 dense 检索（embedder 复用）与 PGVECTOR_DSN。"
        )
    return memory_runtime


async def ensure_tools(app: FastAPI) -> Any:
    """拿到工具运行时（W8）。`TOOLS=off` 时抛 `ConfigError`。

    与检索/记忆不同，工具链路**不需要加载模型**，所以没有惰性加载的收益，
    但同惰性也无害（第一次请求时装配）。沿用惰性只有一个理由：
    `TOOLS=governed` 但目录不可写时，错误应该出现在第一次使用时并带上
    request_id，而不是启动时让整个进程起不来。
    """
    existing = getattr(app.state, "tools", None)
    if existing is not None:
        return existing

    from growth_agent.tools import build_tool_runtime

    settings: Settings = app.state.settings
    # W16：复用装配根的注册表 / 审批门 / 行为监控，不在这里另建第二份。
    stack = getattr(app.state, "stack", None)
    runtime = build_tool_runtime(settings, stack=stack)
    app.state.tools = runtime
    return runtime


async def _brand_profile(app: FastAPI) -> Any:
    """从长期记忆取品牌调性（W10）。**取不到就用空档，不报错**。

    为什么不让"记忆没开"阻断内容生产：`MEMORY=off` 是合法配置（W7 的两档
    实验变量），内容链路在它下面必须能跑，只是没有调性约束。
    反过来把它做成硬依赖，会让"关掉记忆做对照实验"变成关不掉。
    """
    from growth_agent.pipeline import BrandProfile

    memory_runtime = getattr(app.state, "memory", None)
    if memory_runtime is None:
        return BrandProfile()

    try:
        items = await memory_runtime.recall_for_query("品牌调性 禁用词")
    except Exception:  # noqa: BLE001 - 记忆故障不挡内容链路
        logging.getLogger(__name__).warning("品牌记忆召回失败，按默认调性继续", exc_info=True)
        return BrandProfile()

    tone = ""
    forbidden: list[str] = []
    for item in items:
        if item.key == "brand_tone" and item.value:
            tone = item.value
        elif item.key == "forbidden_words" and item.value:
            forbidden.extend(
                part.strip() for part in item.value.split(",") if part.strip()
            )

    return BrandProfile(tone=tone or BrandProfile.tone, forbidden=tuple(forbidden))


async def ensure_seo(app: FastAPI) -> Any:
    """拿到内容流水线（W10）。与检索共用同一条 `RetrievalPipeline`。

    共用的理由不是省代码：`/v1/answer` 与 `/v1/article` 的引用要能互相对照，
    两条独立的检索链路会给出两套编号，运营核对时说不清"这个 [3] 是哪个 [3]"。
    """
    existing = getattr(app.state, "seo", None)
    if existing is not None:
        return existing

    from growth_agent.pipeline import RetrievalEvidence, SEOPipeline, StyleRewriter

    settings: Settings = app.state.settings
    gateway: LLMGateway = app.state.gateway

    await ensure_answerer(app)
    rag = getattr(app.state, "rag", None)
    if rag is None or getattr(rag, "pipeline", None) is None:
        raise ConfigError("检索链路未就绪，无法装配内容流水线")

    brand = await _brand_profile(app)
    evidence = RetrievalEvidence(
        rag.pipeline,
        top_k=settings.retrieval_top_k,
        max_chars_per_chunk=settings.retrieval_citation_max_chars,
    )
    pipeline = SEOPipeline(gateway, evidence=evidence, brand=brand)
    rewriter = StyleRewriter(gateway, brand=brand)
    app.state.seo = (pipeline, rewriter)
    return app.state.seo


async def ensure_guardrails(app: FastAPI) -> Any:
    """拿到护栏编排器（W10 D4，W16 改为从装配根取）。

    W10 的注释强调「这里不能再建一个 ApprovalGate」：那样同一个动作会在两个
    gate 里各挂一条 pending，人被问两遍，且批了一边另一边仍拦着。W16 的答案
    不是「不注入」，而是**注入同一个实例**——装配根建的 gate 同时给
    `ToolRuntime.approvals` 与 `GuardrailPipeline`，只有一个归属点。

    `/v1/article` 这条链路没有 dangerous 动作，调用时不传 `approval_for`，
    审批层据实记为 skipped，行为不变。
    """
    existing = getattr(app.state, "guardrails", None)
    if existing is not None:
        return existing

    # 没有装配根的裸 FastAPI（部分老测试直接构造）才回退到自建，
    # 保持旧的调用方式可用；生产入口一定走上面的 create_app 装配根。
    from agent_framework.guardrails import GuardrailPipeline

    pipeline = GuardrailPipeline()
    app.state.guardrails = pipeline
    return pipeline


async def close_runtime(app: FastAPI) -> None:
    """释放线程池与连接池。**必须在 lifespan 里调用**，否则进程退出会挂住。"""

    tool_runtime = getattr(app.state, "tools", None)
    if tool_runtime is not None:
        tool_runtime.close()
        app.state.tools = None

    memory_runtime = getattr(app.state, "memory", None)
    if memory_runtime is not None:
        memory_runtime.close()
        app.state.memory = None

    runtime = getattr(app.state, "rag", None)
    if runtime is not None:
        await runtime.aclose()
        app.state.rag = None
        app.state.answerer = None

    # W16：session store 由装配根持有，也由这里收口（Redis 后端有连接池）。
    # 用 getattr 兼容没有装配根的裸 FastAPI 测试替身。
    stack = getattr(app.state, "stack", None)
    session_store = getattr(stack, "session_store", None) if stack is not None else None
    close_session = getattr(session_store, "aclose", None) if session_store is not None else None
    if close_session is not None:
        await close_session()
