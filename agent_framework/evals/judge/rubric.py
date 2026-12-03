"""评分标准（W4 D1）：每个分值配文字锚，否则 LLM 必然往 4 分堆。

为什么"锚"是这一层的全部价值
----------------------------
不给锚时，模型看到"1–5 分"会做一件很自然的事：给 4 分。它既安全又体面，
于是 54 条 case 里有 51 条是 4 分，均分 4.1，方差趋近 0 —— 这个分数无法区分
"好"和"还行"，趋势图上永远是条直线。**一个没有方差的指标等于没有指标。**

## 内容在文件里，代码只负责装配

维度、权重、锚、prompt 文案全部在 `prompts/judge/answer-quality@w4-v1.md`，
由 `agent_framework.prompts.PromptRegistry` 加载并核验指纹。本模块只做两件事：

1. 把 `PromptDoc` 组织成可渲染的 `Rubric`（`from_doc`）；
2. 把模型返回的 JSON 解析成 `JudgeResult`，结构不符时**明确失败**
   （返回 `parse_error` 而不是猜一个中间分）。

这么做是因为：版本号写在代码常量里时，**改内容不会改版本号**。
两周里 `w4-v1` 可能对应六种内容，报告上的分数变化就无法归因了。

评分区间取 1–5 且只允许整数：小数分（4.3）会让一致性校验失去意义——
人工标注做不到小数点后一位，kappa 也就无从计算。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agent_framework.prompts import PromptDoc, PromptRegistry

__all__ = [
    "DEFAULT_RUBRIC",
    "Dimension",
    "JudgeResult",
    "JudgeScore",
    "RATIONALE_MAX_CHARS",
    "RUBRIC_PROMPT_ID",
    "RUBRIC_VERSION",
    "Rubric",
    "RubricParseError",
    "load_rubric",
    "parse_judge_payload",
]

# 默认加载哪一份 prompt 资产。改这里等于换评分尺，属于需要评审的改动。
RUBRIC_PROMPT_ID = "judge.answer-quality"

# 单条 rationale 的字数上限。文件里没写时的兜底值——
# W48 实测：不加限长时 completion 平均 1451 token/条，四个维度的 JSON 不该这么长，
# 而写长正是"引号忘了转义"的温床（24 条里 4 条因之一整条作废）。限长同时省钱与降错。
RATIONALE_MAX_CHARS = 60

# 允许模型把 JSON 包在 ```json fenced block 里：这不是我们要求的格式，
# 但它是真实世界里最高频的一种"不听话"，为此丢掉整批评测不值得。
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

# 模板变量：双花括号。用双括号是为了不与 JSON 示例里的单花括号打架——
# prompt 正文里必然出现 `{"scores": {...}}`，单括号占位会被自己替换掉。
_TEMPLATE_VAR = re.compile(r"\{\{(\w+)\}\}")

# 文件没给 template 时的骨架。**只含装配逻辑，不含评分口径**：
# 口径（说什么）在文件里，骨架（怎么拼）在这里。
_DEFAULT_TEMPLATE = """{{preamble}}

评分维度和锚定描述：
{{dimensions}}

只输出一个 JSON 对象，不要任何解释性前后缀：
{{json_shape}}

{{footer}}

格式硬约束（违反会导致整条评审作废）：
{{format_rules}}"""

_DEFAULT_BLOCKS: dict[str, Any] = {
    "preamble": [
        "你是严格的答案质量评审员。按下面的维度和分值锚给答案打分。",
        "分值范围 {{low}}–{{high}} 的整数，不许给小数。",
    ],
    "footer": [
        "rationale 必须指向答案里的具体内容（引用原文片段或指出缺失），",
        "不要写“整体不错”这类无法核对的评语。",
    ],
    "format_rules": [
        "每个 rationale 不超过 {{rationale_max_chars}} 字；",
        'rationale 里不要出现 ASCII 双引号（"）；要引述原文片段或字段名，改用中文引号「」；',
        "JSON 的引号与逗号必须是半角 ASCII，字符串内部不许换行。",
    ],
}


def _fill_block(value: Any, mapping: Mapping[str, str]) -> str:
    """把块值渲染成文本。

    list 逐项渲染后换行拼接：文件里写数组是为了可读（一条约束一行），
    渲染时就是普通的换行文本——模型不会因为看到 YAML 数组标记而多给分。

    未知变量**保留原样**，由 `Rubric.render()` 统一检查并报错：
    在这里抛错拿不到"哪个变量没定义"的全貌，只能一次报一个。
    """

    if isinstance(value, str | int | float):
        return _TEMPLATE_VAR.sub(
            lambda match: mapping.get(match.group(1), match.group(0)), str(value)
        )

    if isinstance(value, Sequence):
        return "\n".join(_fill_block(item, mapping) for item in value)

    raise TypeError(f"prompt 块只支持字符串或数组，实际 {type(value).__name__}")


class RubricParseError(ValueError):
    """模型输出不符合 rubric 要求的 JSON 结构。

    单独一个异常类型是为了让调用方能把"模型没按格式答"与"网关报错"分开：
    前者降级为 `judge_score=None` 并告警，后者走 `LLMError` 的重试/中断路径。
    """


@dataclass(frozen=True, slots=True)
class Dimension:
    """一个评分维度。

    五个字段里只有 `anchors` 真正约束模型——`key`/`label`/`question` 是容器，
    换了它们分数不会变，但数据格式或 prompt 会变。逐个含义见字段注释。
    """

    # 进 JSON 与落盘的稳定标识（ASCII）。改它等于改历史数据格式：
    # 上一周的 `{"fact": 4}` 在新版本里会变成"未知维度"直接解析失败。
    key: str

    # 只出现在 prompt 里的人读名字（"事实准确"）。可以随时改文案，不影响数据。
    label: str

    # 权重，所有维度之和必须为 1.0。不是"重要性排序"：它直接乘进 overall，
    # 和不为 1 会让总分落到 1–5 之外，报告里看着像 bug。
    weight: float

    # 这个维度"评什么"的一句话说明，渲染进 prompt。必须是可判断的提问，
    # 不能是"是否优秀"这类形容词——模型对形容词的回答就是给 4 分。
    question: str

    # 1/3/5 三档锚定。2/4 分由"介于两档之间"隐含，不单独写——
    # 写全 5 档会让 prompt 长一倍，而模型对相邻档的分辨力并没有变好。
    anchors: Mapping[int, str]

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"{self.key}: weight 必须为正，实际 {self.weight}")

        missing = [score for score in (1, 3, 5) if score not in self.anchors]

        if missing:
            raise ValueError(
                f"{self.key}: 缺少 {missing} 分锚定。没有文字锚的分值区间，"
                "模型会一律给中间的 4 分，指标失去区分度"
            )


@dataclass(frozen=True, slots=True)
class Rubric:
    """一组维度 + 权重 + 渲染骨架。`version` 与 `digest` 一起进报告。"""

    # 人读名字（"answer-quality"）。进报告标题，不进解析逻辑。
    name: str

    # 版本号（如 `w4-v1`），随每条 `JudgeResult` 落盘。它的唯一用途是回答
    # "这两周的 judge_score 为什么不可比"——因为中间改过 rubric。
    version: str

    # 维度列表。顺序即 prompt 里的编号顺序，`overall` 按权重求和与顺序无关。
    dimensions: tuple[Dimension, ...] = field(default_factory=tuple)

    # 分值域固定：换成 1–10 会让历史数据不可比，且人工标注更难对齐。
    low: int = 1
    high: int = 5

    # rationale 的字数上限，作为模板变量喂进 prompt。
    rationale_max_chars: int = RATIONALE_MAX_CHARS

    # 渲染骨架（双花括号占位）。空则用 `_DEFAULT_TEMPLATE`。
    template: str = ""

    # 其余模板块（preamble / footer / format_rules …）。由文件决定有哪些，
    # 代码不认识具体名字——这正是"改文案不用改代码"的前提。
    blocks: Mapping[str, Any] = field(default_factory=dict)

    # 内容指纹与来源标识。**必须进报告**：只有版本号时，
    # 同一版本号被复用的情况无从发现。
    digest: str = ""
    prompt_ref: str = ""

    def __post_init__(self) -> None:
        if not self.dimensions:
            raise ValueError("rubric 至少要有一个维度")

        keys = [item.key for item in self.dimensions]

        if len(set(keys)) != len(keys):
            raise ValueError(f"维度 key 重复：{keys}")

        total = sum(item.weight for item in self.dimensions)

        if abs(total - 1.0) > 1e-6:
            # 权重和不为 1 时 overall 会落在 1–5 之外，报告里看着像 bug。
            raise ValueError(f"权重之和必须为 1.0，实际 {total:.3f}")

    @classmethod
    def from_doc(cls, doc: PromptDoc) -> Rubric:
        """从加载好的 `PromptDoc` 构造。

        不在这里读文件、也不在这里校验指纹——那是 `PromptRegistry` 的职责。
        两处都做会出现"绕过 registry 直接构造 Rubric"的路径，这条路一旦存在，
        指纹校验就有了一个后门。
        """

        spec = doc.spec
        raw_dimensions = spec.get("dimensions")

        if not isinstance(raw_dimensions, list) or not raw_dimensions:
            raise ValueError(f"{doc.ref}: front-matter 缺少 dimensions")

        dimensions = tuple(
            Dimension(
                key=str(item["key"]),
                label=str(item["label"]),
                weight=float(item["weight"]),
                question=str(item["question"]),
                anchors={int(score): str(text) for score, text in item["anchors"].items()},
            )
            for item in raw_dimensions
        )

        prompt = spec.get("prompt") or {}

        if not isinstance(prompt, dict):
            raise ValueError(f"{doc.ref}: front-matter 的 prompt 必须是映射")

        # `name` 允许显式声明；没写就取 id 的最后一段（judge.answer-quality → answer-quality）。
        name = str(spec.get("name") or doc.id.rsplit(".", 1)[-1])

        return cls(
            name=name,
            version=doc.version,
            dimensions=dimensions,
            low=int(spec.get("low", 1)),
            high=int(spec.get("high", 5)),
            rationale_max_chars=int(spec.get("rationale_max_chars", RATIONALE_MAX_CHARS)),
            template=str(prompt.get("template") or ""),
            blocks={key: value for key, value in prompt.items() if key != "template"},
            digest=doc.digest,
            prompt_ref=doc.ref,
        )

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(item.key for item in self.dimensions)

    def dimension(self, key: str) -> Dimension:
        for item in self.dimensions:
            if item.key == key:
                return item

        raise KeyError(key)

    def render(self) -> str:
        """渲染成 system prompt。

        刻意不写"请严格评分"这类空话：真正约束模型的是**锚定描述**，
        而锚定描述必须是可观察的行为（"漏掉一个次要子问题"），
        不是形容词（"较好""一般"）。

        两遍替换：先解块内变量（`preamble` 里的 `{{low}}`），再代入骨架。
        一遍做不到——块的内容本身含占位符，替换顺序会影响结果。
        """

        scalars: dict[str, str] = {
            "low": str(self.low),
            "high": str(self.high),
            "rationale_max_chars": str(self.rationale_max_chars),
        }
        blocks = {**_DEFAULT_BLOCKS, **self.blocks}
        filled = {key: _fill_block(value, scalars) for key, value in blocks.items()}

        variables = {
            **scalars,
            **filled,
            "dimensions": self._render_dimensions(),
            "json_shape": self._json_shape(),
        }

        text = _fill_block(self.template or _DEFAULT_TEMPLATE, variables)
        leftover = _TEMPLATE_VAR.findall(text)

        if leftover:
            # 少一个变量会让 prompt 里留下 `{{footer}}`，模型很可能把它照抄进输出。
            # 静默渲染出半成品 prompt 比直接报错危险得多。
            raise ValueError(f"prompt 模板里有未定义的变量：{sorted(set(leftover))}")

        return text

    def _render_dimensions(self) -> str:
        lines: list[str] = []

        for index, item in enumerate(self.dimensions, start=1):
            lines.append(f"{index}. {item.label}（key={item.key}，权重 {item.weight:g}）")
            lines.append(f"   评什么：{item.question}")

            for score in sorted(item.anchors):
                lines.append(f"   {score} 分：{item.anchors[score]}")

            lines.append("")

        return "\n".join(lines).rstrip()

    def _json_shape(self) -> str:
        """JSON 结构由维度列表拼出，不写死在模板里。

        新增维度时忘改 JSON 示例 → 模型按旧结构答 → 解析报"缺少维度"，
        这个 bug 在每个改 rubric 的人身上都会发生一次。
        """

        body = ", ".join(
            f'"{item.key}": {{"score": <整数>, "rationale": "<一句证据>"}}'
            for item in self.dimensions
        )
        return '{"scores": {' + body + "}}"


def load_rubric(
    prompt_id: str = RUBRIC_PROMPT_ID, *, registry: PromptRegistry | None = None
) -> Rubric:
    """从 `prompts/` 加载评分尺。

    `PROMPT_PINS` 里有这个 id 时按 pin 取版本——这是 L1 回滚点，必须生效，
    否则"回滚了但实际还在跑新版"这类事故无从发现。pin 指错直接抛错，不回落。
    """

    from agent_framework.prompts import env_pins

    registry = registry or PromptRegistry()
    pinned = env_pins().get(prompt_id)
    # pin 的值可能是 `w4-v1` 或 `w4-v1#3f5e279f`，带指纹时只有 `resolve()`
    # 会做前缀校验——用 `get()` 会把 `#digest` 当成版本号的一部分。
    doc = registry.resolve(f"{prompt_id}@{pinned}") if pinned else registry.get(prompt_id)

    return Rubric.from_doc(doc)


# 模块级默认值。**没有内置副本**：保留一份代码里的维度表，就会出现
# "文件说 0.4、代码说 0.5，跑起来用哪个"的双真相，而双真相等于没有真相。
# 找不到 prompts/ 时这里直接抛错——那是部署错误，不该降级成一个静默的旧口径。
DEFAULT_RUBRIC = load_rubric()
RUBRIC_VERSION = DEFAULT_RUBRIC.version


@dataclass(frozen=True, slots=True)
class JudgeScore:
    """单个维度的得分。`rationale` 为空视为不合格：无法核对的分数不可审计。"""

    # 与 `Dimension.key` 对应，用来把分数映射回维度与权重。
    key: str

    # 1–5 的整数。小数被 `parse_judge_payload` 直接判为解析失败，
    # 因为人工标注做不到小数点后一位，kappa 也就无从计算。
    score: int

    # 打分依据，必须指向答案里的具体内容。为空视为不合格：
    # 无法核对的分数不可审计，事后没人能说清"这个 3 分是怎么来的"。
    rationale: str = ""


@dataclass(frozen=True, slots=True)
class JudgeResult:
    """一次评审的完整结果。

    `parse_error` 非空时 `scores` 为空、`overall` 为 `None`——**绝不补一个中间分**。
    "评不了"和"评了 3 分"在报告里是两件事：前者说明 judge 链路有问题，
    后者说明答案一般。混同会让 judge 的故障伪装成质量下降。
    """

    # 各维度得分。解析成功时长度恒等于 `Rubric.dimensions`（缺一个就整条失败，
    # 不做"按已有维度重归一"）。
    scores: tuple[JudgeScore, ...] = ()

    # 这次评审用的模型 alias。**必须落盘**：judge 与被评模型同源时会系统性
    # 偏好自己的措辞风格（self-preference bias），读者要靠这个字段自己判断。
    judge_alias: str = ""

    # 评审时的 rubric 版本。与当前常量不同时，说明这条分数来自旧口径。
    rubric_version: str = RUBRIC_VERSION

    # 非空即"这次没评成"：模型没按 JSON 答、缺维度、分数越界、或调用直接失败。
    # 此时 `scores` 为空、`overall()` 返回 None，**绝不补一个中间分**。
    parse_error: str | None = None

    # 评审自身的开销（ms / token / 成本 / 币种）。与"被评答案"的成本分开记，
    # W11 成本看板要能回答"judge 吃掉了多少预算"。
    latency_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float | None = None
    currency: str | None = None

    @property
    def available(self) -> bool:
        return self.parse_error is None and bool(self.scores)

    def score_of(self, key: str) -> int | None:
        for item in self.scores:
            if item.key == key:
                return item.score

        return None

    def overall(self, rubric: Rubric) -> float | None:
        """加权均值。缺维度时返回 `None`，不做"按已有维度重归一"。

        重归一看起来更宽容，实际会让"只答了一个维度"的评审拿到 5 分，
        然后这条 case 在趋势图上变成一个好看的点。
        """

        if not self.available:
            return None

        total = 0.0

        for item in rubric.dimensions:
            value = self.score_of(item.key)

            if value is None:
                return None

            total += value * item.weight

        return round(total, 4)

    def as_dict(self) -> dict[str, Any]:
        return {
            "scores": {item.key: item.score for item in self.scores},
            "rationales": {item.key: item.rationale for item in self.scores},
            "overall": None if not self.available else None,  # 由调用方带 rubric 填充
            "judge_alias": self.judge_alias,
            "rubric_version": self.rubric_version,
            "parse_error": self.parse_error,
            "latency_ms": self.latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost": self.cost,
            "currency": self.currency,
        }


def parse_judge_payload(text: str, rubric: Rubric, *, alias: str = "") -> JudgeResult:
    """把模型输出解析成 `JudgeResult`。

    四种失败都会被明确报错，不猜：
    - 不是 JSON（含被 ``` 包住的情况先剥壳）
    - 缺 `scores`
    - 缺某个维度 / 多了未知维度（多余的维度通常意味着 prompt 与解析器版本错位）
    - 分值不是整数或超出 1–5
    """

    payload = _extract_json(text)

    if not isinstance(payload, dict):
        raise RubricParseError(f"输出不是 JSON 对象：{text[:120]!r}")

    raw_scores = payload.get("scores")

    if not isinstance(raw_scores, dict):
        raise RubricParseError(f"缺少 scores 对象：{text[:120]!r}")

    unknown = sorted(set(raw_scores) - set(rubric.keys))

    if unknown:
        raise RubricParseError(f"出现 rubric 未定义的维度 {unknown}；rubric 版本 {rubric.version}")

    missing = [key for key in rubric.keys if key not in raw_scores]

    if missing:
        raise RubricParseError(f"缺少维度 {missing}；rubric 版本 {rubric.version}")

    scores: list[JudgeScore] = []

    for key in rubric.keys:
        entry = raw_scores[key]

        if isinstance(entry, int | float):
            # 容忍 "scores": {"fact": 4} 这种压缩写法：结构差异不影响分数解释。
            value, rationale = entry, ""
        elif isinstance(entry, dict):
            value = entry.get("score")
            rationale = str(entry.get("rationale") or "")
        else:
            raise RubricParseError(f"维度 {key} 的值既不是数字也不是对象：{entry!r}")

        if isinstance(value, bool) or not isinstance(value, int | float):
            raise RubricParseError(f"维度 {key} 的 score 不是数字：{value!r}")

        numeric = float(value)

        if numeric != int(numeric):
            raise RubricParseError(
                f"维度 {key} 的 score={numeric} 是小数；小数分无法与人工标注对齐"
            )

        if not rubric.low <= int(numeric) <= rubric.high:
            raise RubricParseError(
                f"维度 {key} 的 score={int(numeric)} 超出 {rubric.low}–{rubric.high}"
            )

        scores.append(JudgeScore(key=key, score=int(numeric), rationale=rationale))

    return JudgeResult(scores=tuple(scores), judge_alias=alias, rubric_version=rubric.version)


def _extract_json(text: str) -> Any:
    stripped = text.strip()

    fenced = _FENCE.search(stripped)

    if fenced:
        stripped = fenced.group(1).strip()

    try:
        return json.loads(stripped)
    except ValueError as exc:
        # 有些模型会在 JSON 前后加一句"好的，评分如下："。只在这种情况下
        # 退一步找第一个 { 到最后一个 } —— 不扩大到"正则捞数字"，那太容易捞错。
        start = stripped.find("{")
        end = stripped.rfind("}")

        if start >= 0 and end > start:
            try:
                return json.loads(stripped[start : end + 1])
            except ValueError:
                pass

        raise RubricParseError(_json_error_hint(exc, stripped)) from exc


def _json_error_hint(exc: ValueError, text: str) -> str:
    """把 JSON 解析失败定位到**出错位置**，而不是只给开头 120 字符。

    `JSONDecodeError.pos` 是唯一能直接指认病灶的信息。W48 那 4 条失败的报错
    都写着 "char 390" 附近，而原文只截了前 120 字符——等于什么都没说，只能
    靠猜。这里给出 pos ± 40 的窗口：一眼能看出是漏转义的引号、全角逗号，
    还是被 max_tokens 截断的半个字符串。
    """

    pos = getattr(exc, "pos", None)

    if isinstance(pos, int) and 0 <= pos <= len(text):
        left = max(0, pos - 40)
        right = min(len(text), pos + 40)

        return f"输出不是合法 JSON：{exc}；出错位置 char {pos}（±40 窗口）：{text[left:right]!r}"

    return f"输出不是合法 JSON：{exc}；原文 {text[:120]!r}"
