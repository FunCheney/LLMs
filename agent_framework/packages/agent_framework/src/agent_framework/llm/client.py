"""客户端层：重试 / 计量 / 日志 / fallback 的唯一归属（ADR-003 / ADR-008）。

**ADR-008：这里用编排方法，不用装饰器链。** 原因不是风格：
流式重试的正确性依赖一个运行时状态 `committed`（是否已把事件吐给用户），
装饰器把 `stream()` 当黑盒拿不到它；而在 async generator 边界上，
`yield` 之后抛出的异常也无法被外层装饰器捕获重放（§3.7 明令禁止）。

分清两个对象：

- `LLMClient`（base.py）= **adapter**，只做 wire ↔ internal 翻译；
- `LLMGateway`（本文件）= 编排者，持有路由、重试、计量、日志、fallback。

把这两者混成一个类，是这类项目最常见的返工来源。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import httpx

from ..config import Catalog, ConfigError, Settings
from ..observability import (
    RequestLog,
    compute_cost,
    current_request_id,
    emit,
    emit_candidate_failure,
)
from ..observability.recorder import (
    ModelCallScope,
    active,
    build_message_parts,
    current_segments,
)
from ..observability.semantics import (
    A_CALL_ID,
    A_SNAPSHOT_ID,
    EVENT_FIRST_TOKEN,
    GEN_AI_CHAT,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_RESPONSE_FINISH,
    GEN_AI_SYSTEM,
    GEN_AI_USAGE_INPUT,
    GEN_AI_USAGE_OUTPUT,
    LANGFUSE_OBSERVATION_INPUT,
    LANGFUSE_OBSERVATION_OUTPUT,
    SpanKind,
)
from ..observability.tracing import Span, span
from .base import Capability, LLMClient
from .errors import (
    BadRequestError,
    CapabilityError,
    LLMError,
    UpstreamServerError,
    UpstreamTimeoutError,
    error_code_for,
)
from .registry import Registry
from .router import Router
from .types import (
    FinishReason,
    LLMResponse,
    Message,
    StreamEvent,
    StreamEventType,
    ToolChoice,
    ToolSpec,
    Usage,
)

if TYPE_CHECKING:  # 只为注解：运行时不 import，避免 client ↔ resilience 的环
    from ..resilience.circuit_breaker import CircuitBreaker
    from ..resilience.semantic_cache import SemanticCache

_LOG = logging.getLogger("agent_framework.llm")


def _recording_tag(kind: str, value: str) -> str:
    """受控内容标签。无 Recording 时返回空串，观测关闭不产生任何计算。"""

    recording = active()
    return recording.tag(kind, value) if recording is not None else ""

# 这些事件一旦发出，就**不能再重试**：用户已经看见内容了（§3.7 红线）。
_COMMITTING_EVENTS = frozenset(
    {
        StreamEventType.TEXT_DELTA,
        StreamEventType.REASONING_DELTA,
        StreamEventType.TOOL_CALL,
    }
)

# 首 token 计时只认这两个：reasoning_delta 不算，否则思考型模型的 p95 会虚高到 5s+。
_FIRST_TOKEN_EVENTS = frozenset(
    {StreamEventType.TEXT_DELTA, StreamEventType.TOOL_CALL}
)


@dataclass(slots=True)
class ChatCall:
    """一次调用的意图。业务层只构造这个，不接触任何厂商字段。"""

    messages: list[Message]
    task: str = "chat"
    tools: list[ToolSpec] | None = None
    tool_choice: ToolChoice | None = None

    # 覆盖路由，仅调试用（评测集钉模型时也会用到）。
    model: str | None = None

    opts: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChatOutcome:
    """响应 + 路由/重试元信息。

    为什么不把这些字段塞进 `LLMResponse`：那是契约层（§3.4），
    `retry_count` / `fallback_from` 是客户端层的运营信息，混进去会让
    契约层为客户端实现背锅。
    """

    response: LLMResponse
    alias: str
    retry_count: int = 0
    fallback_from: str | None = None
    # W11 D2：降级的**结构化标记**。不靠文案判断——
    # 靠文案判断的降级在换一次措辞之后就失效了，而失效时没有测试会红。
    degraded: bool = False
    # W11 D5：语义缓存命中。与 degraded 分开：命中缓存是"答案是对的但没花钱"，
    # 降级是"答案不是真答案"。合成一个字段会让成本报告与质量报告互相污染。
    cache_hit: bool = False


class LLMGateway:
    """把 adapter 组织成一条可运营的链路。"""

    def __init__(
        self,
        *,
        registry: Registry,
        router: Router,
        catalog: Catalog,
        settings: Settings,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.perf_counter,
        breaker: CircuitBreaker | None = None,
        cache: SemanticCache | None = None,
    ) -> None:
        self._registry = registry
        self._router = router
        self._catalog = catalog
        self._settings = settings
        self._sleep = sleep
        self._clock = clock
        # W11 D2：熔断器。**在这里而不是在 4 个业务调用点**——
        # 业务代码要关心的是"结果对不对"，"上游还能不能打"是链路自己的事；
        # 放在调用点意味着新增一个调用点就漏一个。
        #
        # 它包的是**整条候选链**，不是单次尝试：失败计数单位是"一次 chat()"，
        # 而那次内部可能已经重试 3 次、换过 2 个候选（ADR-003，不造第二次重试）。
        self._breaker = breaker
        # W11 D5：语义缓存。同样挂在链路里——业务层不该知道"这条答案是不是复用的"。
        # 它**在熔断器之内**（`_chat_impl` 里），所以命中缓存不消耗熔断配额：
        # 一个已经被上游打成 OPEN 的系统，仍然应该能靠缓存返回老答案。
        self._cache = cache

    # -- 预检 ------------------------------------------------------------ #

    def precheck(self, call: ChatCall, *, stream: bool = False) -> str:
        """路由 + 取 adapter + 能力校验，返回选中的 alias。

        **必须在构造 `StreamingResponse` 之前调用。** 因为 StreamingResponse 是
        先发 header 再迭代 body，一旦进了生成器，任何错误都只能变成
        200 + `event: error`——调用方会以为请求成功了。
        """

        aliases = self._plan(call)
        alias = aliases[0]
        self._ensure_capabilities(alias, call, stream=stream)

        return alias

    # -- 非流式 ---------------------------------------------------------- #
    async def chat(self, call: ChatCall) -> ChatOutcome:
        """熔断器**唯一**的挂载点。

        没配熔断器时行为与 W10 完全一致（`self._breaker is None` → 直通），
        这样"加了一层保护"不会变成"改了所有既有行为"。

        打开期间抛 `CircuitOpenError`（503 `CIRCUIT_OPEN`）而不进候选链：
        重试与换候选在上游全挂时只是把 3 倍流量打到一个已经挂了的地方。
        """

        # 观测：逻辑调用在熔断器**之前**建立。熔断打开时一次上游请求都没发生，
        # 但这次逻辑调用确实发生过——两者分开才数得出"调用 1 次、尝试 0 次"。
        # 快照声明的是 Gateway 收到的规范化输入，不复原厂商内部模板。
        scope = ModelCallScope(purpose=call.task, requested_model=call.model or "")
        if scope.call_id:
            segments = current_segments()
            scope.snapshot(
                input_tag=self._input_tag(call),
                # 有来源片段就用 segments 级；没有就老实降级为 messages。
                # 降级是诚实的——不能从拼好的文本反推来源占比。
                provenance="segments" if segments else "messages",
                parts=segments or build_message_parts(call.messages, tag=_recording_tag),
                tools_tag=self._tools_tag(call),
            )
        try:
            if self._breaker is None:
                outcome = await self._chat_impl(call, scope)
            else:
                outcome = await self._breaker.call(lambda: self._chat_impl(call, scope))
        except BaseException:
            scope.close("error")
            raise
        scope.close("cache_hit" if outcome.cache_hit else "ok", cache_hit=outcome.cache_hit)
        return outcome

    def _input_tag(self, call: ChatCall) -> str:
        """输入指纹：角色 + 长度 + 工具数。只用于比较，不能复原输入。"""

        if not active():
            return ""
        payload = [
            [(m.role, len(str(m.content))) for m in call.messages],
            len(call.tools or []),
        ]
        return _recording_tag("input", json.dumps(payload, ensure_ascii=False))

    def _tools_tag(self, call: ChatCall) -> str:
        if not call.tools or not active():
            return ""
        return _recording_tag("tools", ",".join(sorted(t.name for t in call.tools)))

    @staticmethod
    def _snapshot_id(scope: ModelCallScope | None) -> str:
        """本次逻辑调用的快照 id。重试与降级复用同一份，不每试一次生成一份。"""

        if scope is None or not scope.call_id or scope.recording is None:
            return ""
        call = scope.recording.calls.get(scope.call_id)
        return call.snapshot_id if call else ""

    async def _chat_impl(self, call: ChatCall, scope: ModelCallScope | None = None) -> ChatOutcome:
        # ── 阶段 0：语义缓存。命中就不路由、不花钱、不打上游。
        cached = await self._cache_lookup(call)
        if cached is not None:
            self._emit_cache_hit(call, cached)
            return cached

        # ── 阶段 1：路由。_plan 内部已经做完结构校验：
        #    call.model 拼错（调用方输入问题）→ BadRequestError(400)
        #    路由里的 alias 在 models.yaml 里不存在（我方配置问题）→ ConfigError(500)
        aliases = self._plan(call)
        tier = self._tier(call)  # 只用于日志：task 所属的 tier（cheap/strong/...）
        fallback_from: str | None = None  # 记录"我是从哪个 alias 掉下来的"，写进日志
        last_error: LLMError | None = None  # 保留最后一次真实错误，全链失败时抛它（不要造新错）
        started_all = self._clock()  # 整条链的起点，只用于「全链失败」那条日志的耗时

        # ── 阶段 2：候选维度（fallback 链）
        for alias in aliases:
            # 能力校验放在每次尝试之外：能力是静态属性，重试 3 次不该校验 3 次。
            # 注意：这里抛的 CapabilityError 不进入 except（在 try 外），
            #      即"候选不支持 tools"会直接终止整个调用，而不是换下一个候选。
            adapter = self._ensure_capabilities(alias, call, stream=False)
            model = self._registry.get_model(alias)  # 取价格表；放在 attempt 循环外避免重复查
            started = self._clock()  # 该候选的起点（注意：包含后续退避等待）

            # ── 阶段 3：重试维度
            for attempt in range(1, self._settings.max_attempts + 1):
                # span 只包「一次真实 HTTP」，不是包整个 chat()：
                # 重试 3 次就该有 3 个 span，trace 里才看得出是第几次才通。
                # W13：四级语义的 generation 层（§3.1 L3）；属性名只从 semantics 取。
                # `langfuse.observation.input` 默认由 exporter 哈希，不落正文（C7）。
                async with span(
                    GEN_AI_CHAT,
                    kind=SpanKind.GENERATION,
                    task=call.task,
                    attempt=attempt,
                    stream=False,
                    attributes={
                        GEN_AI_SYSTEM: adapter.name,
                        GEN_AI_REQUEST_MODEL: alias,
                        LANGFUSE_OBSERVATION_INPUT: str(call.messages),
                        # 多次尝试共享同一个 call_id 与 snapshot_id：输入本来就是同一份，
                        # 分开记会让"逻辑调用数"看起来等于"真实请求数"。
                        A_CALL_ID: (scope.call_id if scope else "") or None,
                        A_SNAPSHOT_ID: self._snapshot_id(scope) or None,
                    },
                ) as current_span:
                    attempt_started = self._clock()
                    try:
                        # adapter.chat 只做协议翻译（OpenAI/Anthropic/Qwen 各家格式 → LLMResponse）
                        # **call.opts 透传**：temperature / max_tokens 等厂商中立参数，网关不认识具
                        # 体字段
                        response = await adapter.chat(
                            call.messages,
                            call.tools,
                            tool_choice=call.tool_choice,
                            **call.opts,
                        )
                    except (LLMError, httpx.HTTPError) as exc:
                        # 统一异常口径：adapter 内部的 httpx 传输错误在这里翻译成 UpstreamTimeout/Up
                        # streamServer，
                        # 否则 ConnectError 会以原始形态冒到 HTTP 层，变成没法归因的 500。
                        error = self._as_llm_error(exc, adapter)
                        # 失败 span 也带 error_code，便于按码归因
                        self._mark_span_error(current_span, error)
                        # 失败尝试的成本是**未知**，不是 0：超时请求拿不到 usage。
                        # 记成 0 会让"总成本"在故障期间看起来反而下降。
                        if scope is not None:
                            scope.attempt(
                                provider=adapter.name,
                                model=alias,
                                status="error",
                                span_id=current_span.span_id,
                                error_code=error_code_for(error),
                                latency_ms=(self._clock() - attempt_started) * 1000,
                            )

                        # 是否重试只看 error.retryable（由 errors.py 按 429/402/5xx/code 白名单判定
                        # ），
                        # 这里不再写 if status == 429 —— 同一份逻辑两处实现，必然改一处漏一处。
                        if not self._should_retry(error, attempt):
                            last_error = error
                            # 候选"最终失败"单独打 WARNING，不进 RequestLog：
                            # 一个请求可能试 3 个候选，但只允许产出一条 RequestLog，
                            # 否则 W11 统计请求量和成本时会翻倍。
                            emit_candidate_failure(
                                alias, attempt, error_code_for(error), str(error)
                            )
                            break  # 跳出重试循环 → 进入下一个候选（fallback）

                        # 可重试：指数退避 + 抖动（限流时听上游 Retry-After）
                        _LOG.info(
                            "retry alias=%s attempt=%d code=%s",
                            alias, attempt, error_code_for(error),
                        )
                        await self._sleep(self._delay(attempt - 1, error.retry_after))
                        continue

                    # ── 阶段 4：成功路径（以下代码只在没抛异常时执行）
                    latency_ms = (self._clock() - started) * 1000
                    # 兜底：adapter 没填就用适配器名
                    response.provider = response.provider or adapter.name
                    response.latency_ms = latency_ms  # 延迟由网关测，不信上游
                    # 计费只写一份（observability.py）
                    cost = compute_cost(model.pricing, response.usage)

                    if scope is not None:
                        # 状态，成本，token 等记录
                        scope.attempt(
                            provider=adapter.name,
                            model=alias,
                            status="ok",
                            span_id=current_span.span_id,
                            latency_ms=latency_ms,
                            # 厂商没给 usage 时 adapter 会估算，必须标出来——
                            # 估算值与上报值在成本审计里不是一回事。
                            usage_source=(
                                "estimated" if response.usage.estimated else "reported"
                            ),
                            input_tokens=response.usage.input_tokens,
                            output_tokens=response.usage.output_tokens,
                            cost_usd=cost,
                        )

                    # 先把这次调用的运营指标挂到 span 上（token/成本/延迟/finish_reason/第几次重试）
                    current_span.attributes.update({
                        GEN_AI_USAGE_INPUT: response.usage.input_tokens,
                        GEN_AI_USAGE_OUTPUT: response.usage.output_tokens,
                        "cost": cost,
                        "currency": model.pricing.currency,
                        "latency_ms": round(latency_ms, 3),
                        GEN_AI_RESPONSE_FINISH: str(response.finish_reason),
                        "retry_count": attempt - 1,
                        LANGFUSE_OBSERVATION_OUTPUT: str(response.message.content),
                    })

                    # 每个请求恰好一条结构化 JSON 日志（字段固定，W11 看板直接读它）
                    emit(RequestLog(
                        request_id=current_request_id(),
                        task=call.task,
                        tier=tier,
                        provider=response.provider,
                        # 注意：日志里 model 记的是 alias（我方别名），provider 才是厂商
                        model=alias,
                        fallback_from=fallback_from,  # 从谁掉下来的，一眼看出降级发生了
                        prompt_tokens=response.usage.input_tokens,
                        completion_tokens=response.usage.output_tokens,
                        cost=cost,
                        currency=model.pricing.currency,
                        latency_ms=round(latency_ms, 3),
                        first_token_ms=None,  # 非流式没有首 token 概念
                        retry_count=attempt - 1,
                        finish_reason=str(response.finish_reason),
                        error_code=None,
                        stream=False,
                        # 厂商没给 usage 时由 adapter 估算，必须标记
                        usage_estimated=response.usage.estimated,
                    ))

                    # 成功即返回，不再尝试后续候选；ChatOutcome 携带路由/重试元信息，
                    # 这些是"客户端层运营信息"，不塞进契约层 LLMResponse。
                    outcome = ChatOutcome(
                        response=response,
                        alias=alias,
                        retry_count=attempt - 1,
                        fallback_from=fallback_from,
                    )
                    await self._cache_store(call, outcome)

                    return outcome

            # ── 阶段 5：该候选彻底失败（重试用尽或不可重试）→ 换下一个候选
            # 单向：fallback 链只绕一圈，绝不回头（避免 primary/fb 互相踢皮球形成活锁）
            fallback_from = alias

        # ── 阶段 6：全链失败
        # 没有 last_error 说明 aliases 为空之类的情况，给一个明确的 BadRequest 而不是 assert
        error = last_error or BadRequestError(
            f"task '{call.task}' 没有可用候选",
            provider="gateway",
        )

        # 失败也要有且只有一条 RequestLog（与成功路径对称）：
        # 少了它，"请求量 / 失败率"只能从 access log 猜。
        emit(RequestLog(
            request_id=current_request_id(),
            task=call.task,
            tier=tier,
            provider=error.provider,
            model=fallback_from or "",  # 最后一个试过的候选
            fallback_from=fallback_from,
            latency_ms=round((self._clock() - started_all) * 1000, 3),  # 这里才用整链耗时
            finish_reason="error",
            error_code=error_code_for(error),
            stream=False,
        ))

        raise error  # 保持异常语义：不返回 None、不吞错，让上层（server 层）统一映射 HTTP 状态码

    # -- 流式 ------------------------------------------------------------ #

    async def stream(self, call: ChatCall) -> AsyncIterator[StreamEvent]:
        """流式调用。逻辑 call 在**首次迭代**时建立，按实际尝试收尾。

        为什么不让每个 delta 算一次请求：一次流式调用是一次逻辑请求，
        delta 是它内部的事件。混在一起会让"模型请求数"虚高几十倍。

        异步生成器在 `yield` 期间会把 ContextVar 暴露给消费方，所以 call 的
        生命周期收在生成器局部：消费方提前 `aclose()` 时仍然收尾，不会漏记。
        """

        scope = ModelCallScope(purpose=call.task, requested_model=call.model or "", stream=True)
        if scope.call_id:
            segments = current_segments()
            scope.snapshot(
                input_tag=self._input_tag(call),
                provenance="segments" if segments else "messages",
                parts=segments or build_message_parts(call.messages, tag=_recording_tag),
                tools_tag=self._tools_tag(call),
            )
        # 显式持有 AsyncGenerator：委托后内层生成器**不能**交给事件循环的 finalizer
        # 回收——那会在另一个 Context 里 reset span 的 ContextVar token。
        inner = cast(AsyncGenerator[StreamEvent, None], self._stream_impl(call, scope))
        try:
            async for event in inner:
                yield event
        except GeneratorExit:
            # 消费方半途关闭：这是"中断"，不是"失败"——上游可能已经成功了一半。
            scope.close("interrupted")
            # 必须在**本生成器的 Context 内**显式关闭内层：交给事件循环的 finalizer
            # 会在另一个 Context 里 reset span 的 ContextVar token，直接抛
            # "Token was created in a different Context"，失败流就从 trace 里消失了。
            await inner.aclose()
            raise
        except BaseException:
            scope.close("error")
            await inner.aclose()
            raise
        else:
            scope.close("ok")
            await inner.aclose()

    async def _stream_impl(
        self, call: ChatCall, scope: ModelCallScope | None = None
    ) -> AsyncIterator[StreamEvent]:
        aliases = self._plan(call)
        tier = self._tier(call)
        fallback_from: str | None = None
        last_error: LLMError | None = None
        started_all = self._clock()

        for alias in aliases:
            adapter = self._ensure_capabilities(alias, call, stream=True)
            model = self._registry.get_model(alias)

            for attempt in range(1, self._settings.max_attempts + 1):
                # 一次尝试一个 span：重试 3 次就有 3 个 span，trace 里直接看出"第几次才通"。
                # `async with` 里 yield 是合法的：span 的生命周期跟着迭代方走，
                # 消费方半途关闭流时 `__aexit__` 仍会导出（否则失败流在 trace 里会消失）。
                async with span(
                    GEN_AI_CHAT,
                    kind=SpanKind.GENERATION,
                    task=call.task,
                    attempt=attempt,
                    stream=True,
                    attributes={
                        GEN_AI_SYSTEM: adapter.name,
                        GEN_AI_REQUEST_MODEL: alias,
                        LANGFUSE_OBSERVATION_INPUT: str(call.messages),
                        A_CALL_ID: scope.call_id if scope else None,
                        A_SNAPSHOT_ID: self._snapshot_id(scope) or None,
                    },
                ) as current_span:
                    started = self._clock()
                    output_parts: list[str] = []
                    output_chars = 0
                    agen = cast(
                        AsyncGenerator[StreamEvent, None],
                        adapter.stream(
                            call.messages,
                            call.tools,
                            tool_choice=call.tool_choice,
                            **call.opts,
                        ),
                    )

                    committed = False
                    first_token_ms: float | None = None
                    usage: Usage | None = None
                    finish_reason: FinishReason = FinishReason.UNKNOWN
                    error: LLMError | None = None

                    try:
                        try:
                            event = await self._first_event(agen, adapter, alias)
                        except LLMError as exc:
                            # 首个事件之前失败 = 用户什么都还没看到 → 允许重试
                            error = exc
                        else:
                            while True:
                                committed = (
                                    committed or event.type in _COMMITTING_EVENTS
                                )

                                if (
                                    first_token_ms is None
                                    and event.type in _FIRST_TOKEN_EVENTS
                                ):
                                    first_token_ms = (self._clock() - started) * 1000
                                    # §3.2：首 token 是事件，不是属性。它让"模型首字慢"
                                    # 与"输出内容过长"在 trace 里能分开看。
                                    current_span.add_event(
                                        EVENT_FIRST_TOKEN,
                                        latency_ms=round(first_token_ms, 3),
                                    )

                                # 输出只留一个有界副本：默认 exporter 会指纹化它，
                                # 显式授权 capture_content=True 时才上报全文。
                                if (
                                    event.type is StreamEventType.TEXT_DELTA
                                    and event.text_delta
                                    and output_chars < 20_000
                                ):
                                    output_parts.append(event.text_delta)
                                    output_chars += len(event.text_delta)

                                if event.usage is not None:
                                    usage = event.usage

                                if event.finish_reason is not None:
                                    finish_reason = event.finish_reason

                                yield event

                                try:
                                    event = await agen.__anext__()
                                except StopAsyncIteration:
                                    break
                                except (LLMError, httpx.HTTPError) as exc:
                                    error = self._as_llm_error(exc, adapter)
                                    break
                    finally:
                        # 放弃半开的流必须显式关闭：不关会把连接留在池里，
                        # 功能测试一天都发现不了，W2 压测立刻 `Too many open files`。
                        await agen.aclose()

                    if error is None:
                        latency_ms = (self._clock() - started) * 1000
                        final_usage = usage or Usage(estimated=True)
                        cost = compute_cost(model.pricing, final_usage)
                        rounded_first = (
                            round(first_token_ms, 3)
                            if first_token_ms is not None
                            else None
                        )

                        if scope is not None:
                            scope.attempt(
                                provider=adapter.name,
                                model=alias,
                                status="ok",
                                span_id=current_span.span_id,
                                latency_ms=latency_ms,
                                usage_source=(
                                    "estimated" if final_usage.estimated else "reported"
                                ),
                                input_tokens=final_usage.input_tokens,
                                output_tokens=final_usage.output_tokens,
                                cost_usd=cost,
                            )

                        current_span.attributes.update(
                            {
                                "first_token_ms": rounded_first,
                                GEN_AI_USAGE_INPUT: final_usage.input_tokens,
                                GEN_AI_USAGE_OUTPUT: final_usage.output_tokens,
                                "cost": cost,
                                "currency": model.pricing.currency,
                                "latency_ms": round(latency_ms, 3),
                                GEN_AI_RESPONSE_FINISH: str(finish_reason),
                                "retry_count": attempt - 1,
                                "usage_estimated": final_usage.estimated,
                                LANGFUSE_OBSERVATION_OUTPUT: "".join(output_parts),
                            }
                        )

                        emit(
                            RequestLog(
                                request_id=current_request_id(),
                                task=call.task,
                                tier=tier,
                                provider=adapter.name,
                                model=alias,
                                fallback_from=fallback_from,
                                prompt_tokens=final_usage.input_tokens,
                                completion_tokens=final_usage.output_tokens,
                                cost=cost,
                                currency=model.pricing.currency,
                                latency_ms=round(latency_ms, 3),
                                first_token_ms=rounded_first,
                                retry_count=attempt - 1,
                                finish_reason=str(finish_reason),
                                error_code=None,
                                stream=True,
                                usage_estimated=final_usage.estimated,
                            )
                        )

                        return

                    if committed:
                        # 已经吐过内容：只能以 error 帧终止，绝不重放（§3.7 红线）。
                        code = error_code_for(error)
                        current_span.status = "error"
                        current_span.error_code = code
                        current_span.attributes["first_token_ms"] = (
                            round(first_token_ms, 3)
                            if first_token_ms is not None
                            else None
                        )
                        # 已提交后中止：上游确实消耗了 token，但 usage 往往拿不到。
                        # 记成未知成本，而不是 0。
                        if scope is not None:
                            scope.attempt(
                                provider=adapter.name,
                                model=alias,
                                status="error",
                                span_id=current_span.span_id,
                                error_code=code,
                                latency_ms=(self._clock() - started) * 1000,
                            )
                        _LOG.warning(
                            "stream aborted after commit alias=%s code=%s", alias, code
                        )
                        emit(
                            RequestLog(
                                request_id=current_request_id(),
                                task=call.task,
                                tier=tier,
                                provider=adapter.name,
                                model=alias,
                                fallback_from=fallback_from,
                                latency_ms=round((self._clock() - started) * 1000, 3),
                                first_token_ms=(
                                    round(first_token_ms, 3)
                                    if first_token_ms is not None
                                    else None
                                ),
                                retry_count=attempt - 1,
                                finish_reason="error",
                                error_code=code,
                                stream=True,
                            )
                        )

                        yield StreamEvent(
                            type=StreamEventType.ERROR,
                            data={
                                "code": code,
                                "message": str(error),
                                "request_id": current_request_id() or "-",
                            },
                        )

                        return

                    last_error = error
                    self._mark_span_error(current_span, error)
                    if scope is not None:
                        scope.attempt(
                            provider=adapter.name,
                            model=alias,
                            status="error",
                            span_id=current_span.span_id,
                            error_code=error_code_for(error),
                            latency_ms=(self._clock() - started) * 1000,
                        )

                    if not self._should_retry(error, attempt):
                        emit_candidate_failure(
                            alias, attempt, error_code_for(error), str(error)
                        )
                        break

                    _LOG.info(
                        "retry stream alias=%s attempt=%d code=%s",
                        alias,
                        attempt,
                        error_code_for(error),
                    )
                    await self._sleep(self._delay(attempt - 1, error.retry_after))

            fallback_from = alias

        error = last_error or BadRequestError(
            f"task '{call.task}' 没有可用候选",
            provider="gateway",
        )

        emit(
            RequestLog(
                request_id=current_request_id(),
                task=call.task,
                tier=tier,
                provider=error.provider,
                model=fallback_from or "",
                fallback_from=fallback_from,
                latency_ms=round((self._clock() - started_all) * 1000, 3),
                finish_reason="error",
                error_code=error_code_for(error),
                stream=True,
            )
        )

        raise error

    # -- 生命周期 -------------------------------------------------------- #

    @property
    def catalog(self) -> Catalog:
        """暴露 catalog 给服务层（并发限额、能力查询都要读它，别各自 load 一次）。"""

        return self._catalog

    @property
    def settings(self) -> Settings:
        return self._settings

    async def aclose(self) -> None:
        await self._registry.aclose()

    @staticmethod
    def _mark_span_error(current_span: Span, error: LLMError) -> None:
        """失败 span 也要有 code。

        没有它，trace 里只看到"慢/失败"，要翻日志才知道是哪类错误；
        而 W4 的根因归因正是按 error_code 分层定位的。
        """

        current_span.status = "error"
        current_span.error_code = error_code_for(error)

    # -- 内部：路由与能力 ------------------------------------------------ #

    def _plan(self, call: ChatCall) -> list[str]:
        aliases = [call.model] if call.model else self._route(call)

        if not aliases:
            raise BadRequestError(
                f"task '{call.task}' 没有任何候选模型"
                f"（router={getattr(self._router, 'name', type(self._router).__name__)}）",
                provider="gateway",
            )

        # 结构错误在这里就暴露，别等到请求发出后。
        #
        # 但两类错误的**归属不同**：`call.model` 来自调用方（调试/评测钉模型），
        # alias 打错是调用方的输入错误 → 400；路由里的 alias 来自 models.yaml，
        # 那是我们自己的配置坏了 → ConfigError → 500。混成一个会让值班同学
        # 为"调用方拼错模型名"收到 500 告警。
        for alias in aliases:
            if call.model is not None:
                try:
                    self._registry.get_model(alias)
                except ConfigError as exc:
                    raise BadRequestError(
                        f"未知的模型 alias '{alias}'", provider="gateway"
                    ) from exc
            else:
                self._registry.get_model(alias)

        return aliases

    def _tier(self, call: ChatCall) -> str:
        return self._catalog.tasks.get(call.task, "default")

    def _route(self, call: ChatCall) -> list[str]:
        """`Router` 协议只回答 "task → 候选"。会看**这一次请求内容**的 Router
        （如 `DifficultyRouter`）额外实现 `route_for(call)`——实现了就走它，
        没实现就退回 `route(task)`。

        用 `getattr` 探测而不是扩协议，是为了让 `TaskRouter` / `StaticRouter`
        一行都不用改，也不给第三方 Router 增加必须实现的成员。

        空结果**不回落**：`route_for` 亲手过滤掉了所有候选（比如两个 alias 都不在
        catalog 里），回落会让这个配置错误被默认路由悄悄掩盖。
        """
        route_for = getattr(self._router, "route_for", None)
        if callable(route_for):
            return list(route_for(call))
        return self._router.route(call.task)

    # -- 内部：语义缓存 -------------------------------------------------- #

    def _cacheable(self, call: ChatCall) -> bool:
        """哪些请求**不许**走缓存。

        两条硬性排除，都是"缓存会给出错答案"而不是"缓存不划算"：

        - **带 tools**：答案取决于工具那一刻的真实返回（天气、库存、用户余额），
          复用一份旧答案等于编造数据；
        - **钉了 model**：调用方明确要某个模型的结果（评测/调试），
          缓存里的 alias 可能不是它，返回过去就是答非所问。

        `opts`（temperature / max_tokens）**不在这里排除，而是进缓存键**。
        原因很实际：产品端每一个调用都带 `temperature`，把它当成"不许缓存"
        等于让语义缓存只在一张白纸请求上生效——那和没做一样。
        不同采样参数 = 不同的键 = 命中不了，这比"整条路径都不缓存"精确得多。
        """

        if self._cache is None:
            return False

        excluded = bool(call.tools or call.model)
        return not excluded

    def _cache_key(self, call: ChatCall) -> str:
        """缓存键 = 最后一问 + 采样参数的指纹。"""

        from ..resilience.semantic_cache import last_user_text

        text = last_user_text(call)
        if not call.opts:
            return text

        payload = json.dumps(call.opts, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
        return f"{text}\x00opts:{digest}"

    async def _cache_lookup(self, call: ChatCall) -> ChatOutcome | None:
        if not self._cacheable(call):
            return None

        assert self._cache is not None  # _cacheable 已保证
        return await self._cache.get(self._cache_key(call))

    async def _cache_store(self, call: ChatCall, outcome: ChatOutcome) -> None:
        if not self._cacheable(call):
            return

        assert self._cache is not None
        await self._cache.put(self._cache_key(call), outcome)

    def _emit_cache_hit(self, call: ChatCall, outcome: ChatOutcome) -> None:
        """命中也必须发**恰好一条** RequestLog。

        少了它，请求量会凭空少一截（看板上的 QPS 与网关实际收到的对不上），
        而"缓存省了多少钱"也失去分母。字段刻意填 0 而不是"沿用上次的数字"：
        这条请求今天确实没花这笔钱。
        """

        try:
            currency = self._catalog.get_model(outcome.alias).pricing.currency
        except ConfigError:
            currency = "USD"  # alias 已从 catalog 里消失（换配置后未清缓存）

        emit(RequestLog(
            request_id=current_request_id(),
            task=call.task,
            tier=self._tier(call),
            provider=outcome.response.provider or "cache",
            model=outcome.alias,
            fallback_from=None,
            prompt_tokens=0,
            completion_tokens=0,
            cost=0.0,
            currency=currency,
            latency_ms=0.0,
            first_token_ms=None,
            retry_count=0,
            finish_reason=str(outcome.response.finish_reason),
            error_code=None,
            stream=False,
            usage_estimated=False,
            cache_hit=True,
        ))

    def _ensure_capabilities(
        self, alias: str, call: ChatCall, *, stream: bool
    ) -> LLMClient:
        """硬需求不满足就抛；软策略（tool_choice）由 adapter 降级、不抛。

        两者不要混：`tools` 是调用方的硬需求（拿不到工具调用，整条链路就没意义），
        `tool_choice=required` 只是策略意图（模型仍可能返回纯文本）。
        """

        adapter = self._registry.get(alias)
        caps = adapter.capabilities

        if call.tools and Capability.TOOLS not in caps:
            raise CapabilityError(
                f"模型 '{alias}' 不支持工具调用",
                provider=adapter.name,
                model=alias,
            )

        if stream and Capability.STREAM not in caps:
            raise CapabilityError(
                f"模型 '{alias}' 不支持流式输出",
                provider=adapter.name,
                model=alias,
            )

        return adapter

    # -- 内部：重试 ------------------------------------------------------ #

    def _should_retry(self, error: LLMError, attempt: int) -> bool:
        """只依赖 `error.retryable` 一个字段。

        retryable 的判定（429 / 402 / 422 / code 白名单）已经在 errors.py 里做完，
        这里再写一遍 `if status == 429` 就是把同一份逻辑放两个地方，
        W11 一定改一处漏一处。
        """

        return error.retryable and attempt < self._settings.max_attempts

    def _delay(self, retry_index: int, retry_after: float | None) -> float:
        """限流听上游的，其余指数退避 + 抖动。

        抖动乘 `0.5 + rand` 而不是 `1 + rand` 是刻意的：多个实例同时被限流时，
        只有**向下**抖动才能把重试打散；向上抖动会让尖峰更高。
        """

        if retry_after is not None:
            return min(retry_after, self._settings.backoff_cap_s) * (
                1 + self._jitter() * 0.1
            )

        base = self._settings.backoff_base_s * (2**retry_index)
        capped = min(base, self._settings.backoff_cap_s)

        return capped * (0.5 + self._jitter())

    @staticmethod
    def _jitter() -> float:
        return random.random()

    # -- 内部：错误与首事件 ---------------------------------------------- #

    def _as_llm_error(self, exc: Exception, adapter: LLMClient) -> LLMError:
        """把 httpx 的传输层异常翻译成内部异常。

        adapter 不负责这件事（它只管 HTTP 语义），所以必须在 client 层做，
        否则 ConnectError 会以原始形态冒到 HTTP 层变成 500。
        """

        if isinstance(exc, LLMError):
            return exc

        provider = adapter.name
        model = adapter.model or None

        if isinstance(exc, httpx.TimeoutException):
            return UpstreamTimeoutError(
                f"上游超时：{exc}", provider=provider, model=model, raw_error=exc
            )

        return UpstreamServerError(
            f"传输层错误：{exc}", provider=provider, model=model, raw_error=exc
        )

    async def _first_event(
        self,
        agen: AsyncGenerator[StreamEvent, None],
        adapter: LLMClient,
        alias: str,
    ) -> StreamEvent:
        """取首个事件，并用 `first_token_timeout` 作为边界（§3.7）。

        空流（立刻 StopAsyncIteration）必须当错误：当成正常结束会返回
        空字符串 + finish_reason=stop，这是最难排查的一类事故
        （表现为"模型偶尔不回答"）。
        """

        timeout = self._settings.first_token_timeout_s

        try:
            return await asyncio.wait_for(agen.__anext__(), timeout=timeout)
        except StopAsyncIteration as exc:
            raise UpstreamServerError(
                "上游返回了空流", provider=adapter.name, model=alias
            ) from exc
        except TimeoutError as exc:
            raise UpstreamTimeoutError(
                f"首 token 超时（{timeout}s）",
                provider=adapter.name,
                model=alias,
            ) from exc
        except httpx.HTTPError as exc:
            raise self._as_llm_error(exc, adapter) from exc
