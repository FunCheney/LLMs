"""W4 D1 · Judge 与一致性系数的边界用例。

这几条测的不是"能不能打分"，而是**打不了分时会不会假装打了**：
解析失败必须 None、缺维度必须 None、空样本必须报错而不是返回 0。
"""

from __future__ import annotations

import pytest

from evals.judge.llm_judge import (
    HeuristicJudge,
    JudgeCase,
    LLMJudge,
    build_judge,
)
from evals.judge.rubric import (
    DEFAULT_RUBRIC,
    Dimension,
    JudgeResult,
    JudgeScore,
    Rubric,
    RubricParseError,
    parse_judge_payload,
)
from evals.judge.stats import (
    bucket,
    distribution,
    mean_absolute_error,
    nominal_kappa,
    quadratic_weighted_kappa,
    spearman,
)

# --------------------------------------------------------------------------- #
# rubric 结构
# --------------------------------------------------------------------------- #


def test_rubric_requires_anchors_on_1_3_5() -> None:
    """缺锚的维度会在构造时炸：没锚的分数区间，模型一律给中间的 4 分。"""

    with pytest.raises(ValueError, match="缺少"):
        Dimension(
            key="fact",
            label="事实",
            weight=1.0,
            question="对不对",
            anchors={3: "还行"},
        )


def test_rubric_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="权重之和"):
        Rubric(
            name="bad",
            version="v0",
            dimensions=(
                Dimension("a", "A", 0.5, "q", {1: "a", 3: "b", 5: "c"}),
                Dimension("b", "B", 0.2, "q", {1: "a", 3: "b", 5: "c"}),
            ),
        )


def test_render_contains_every_anchor_and_the_json_shape() -> None:
    text = DEFAULT_RUBRIC.render()

    for dimension in DEFAULT_RUBRIC.dimensions:
        assert dimension.key in text

        for anchor in dimension.anchors.values():
            assert anchor in text

    # 解析器只认这个结构，prompt 里必须把它写出来
    assert '"scores"' in text and "rationale" in text


def test_render_states_the_three_format_constraints() -> None:
    """限长 + 禁 ASCII 引号必须写进 prompt：W48 的 4 条解析失败全是引号事故。"""

    from evals.judge.rubric import RATIONALE_MAX_CHARS

    text = DEFAULT_RUBRIC.render()

    assert str(RATIONALE_MAX_CHARS) in text
    assert "ASCII 双引号" in text
    assert "「」" in text


def test_parse_error_points_at_the_offending_position() -> None:
    """报错必须带 `pos` 窗口：只给开头 120 字符等于什么都没说。

    W48 的四条失败都报在 char 390 附近，而报错只截了前 120 字符，
    定位全靠猜。
    """

    broken = '{"scores": {"fact": {"score": 5, "rationale": "引了 "name" 但没转义"}}}'

    with pytest.raises(RubricParseError) as excinfo:
        parse_judge_payload(broken, DEFAULT_RUBRIC)

    message = str(excinfo.value)
    assert "出错位置 char" in message
    assert "name" in message  # 出错点必须落在窗口里，能一眼看出是漏转义的引号


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #


def _payload(**overrides: object) -> str:
    scores = {
        "fact": {"score": 4, "rationale": "全部陈述成立"},
        "grounding": {"score": 3, "rationale": "一处找不到对应"},
        "coverage": {"score": 5, "rationale": "主次都答了"},
        "concision": {"score": 4, "rationale": "有一句可删"},
    }
    scores.update(overrides)

    import json

    return json.dumps({"scores": scores}, ensure_ascii=False)


def test_parse_ok() -> None:
    result = parse_judge_payload(_payload(), DEFAULT_RUBRIC, alias="judge-x")

    assert result.available
    assert result.judge_alias == "judge-x"
    assert result.score_of("fact") == 4
    assert result.overall(DEFAULT_RUBRIC) == pytest.approx(4 * 0.4 + 3 * 0.25 + 5 * 0.2 + 4 * 0.15)


def test_parse_accepts_fenced_and_prefixed_output() -> None:
    """模型爱把 JSON 包在 ``` 里或前面加一句话；这是最高频的"不听话"，要容忍。"""

    fenced = "```json\n" + _payload() + "\n```"
    prefixed = "好的，评分如下：\n" + _payload()

    assert parse_judge_payload(fenced, DEFAULT_RUBRIC).available
    assert parse_judge_payload(prefixed, DEFAULT_RUBRIC).available


def test_parse_rejects_missing_dimension() -> None:
    import json

    broken = json.dumps({"scores": {"fact": {"score": 4}}}, ensure_ascii=False)

    with pytest.raises(RubricParseError, match="缺少维度"):
        parse_judge_payload(broken, DEFAULT_RUBRIC)


def test_parse_rejects_unknown_dimension() -> None:
    """多出来的维度通常意味着 prompt 与解析器版本错位，必须炸。"""

    with pytest.raises(RubricParseError, match="未定义"):
        parse_judge_payload(_payload(hallucination={"score": 1}), DEFAULT_RUBRIC)


def test_parse_rejects_decimal_and_out_of_range() -> None:
    with pytest.raises(RubricParseError, match="小数"):
        parse_judge_payload(_payload(fact={"score": 4.5}), DEFAULT_RUBRIC)

    with pytest.raises(RubricParseError, match="超出"):
        parse_judge_payload(_payload(fact={"score": 7}), DEFAULT_RUBRIC)


def test_parse_rejects_non_json() -> None:
    with pytest.raises(RubricParseError):
        parse_judge_payload("我觉得这个答案还不错，给 4 分", DEFAULT_RUBRIC)


def test_unavailable_result_has_no_overall() -> None:
    """解析失败 → overall 必须是 None，绝不能补一个中间分。"""

    result = JudgeResult(parse_error="boom")

    assert not result.available
    assert result.overall(DEFAULT_RUBRIC) is None


def test_missing_dimension_makes_overall_none() -> None:
    """少一个维度时不做"按已有维度重归一"——那会让只答一维的评审拿到 5 分。"""

    partial = JudgeResult(
        scores=(
            JudgeScore("fact", 5, ""),
            JudgeScore("grounding", 5, ""),
            JudgeScore("coverage", 5, ""),
        )
    )

    assert partial.overall(DEFAULT_RUBRIC) is None


# --------------------------------------------------------------------------- #
# LLMJudge：走 gateway，不裸 HTTP
# --------------------------------------------------------------------------- #


class _Registry:
    def __init__(self, client: object) -> None:
        self._client = client

    def get(self, alias: str) -> object:
        return self._client

    def get_model(self, alias: str) -> object:
        return None


class _Response:
    def __init__(self, text: str) -> None:
        from agent_framework.llm.types import FinishReason, Usage

        self.text = text
        self.finish_reason = FinishReason.STOP
        self.tool_calls: list[object] = []
        self.usage = Usage(input_tokens=700, output_tokens=120)
        self.provider = "mock"


class _Outcome:
    def __init__(self, text: str) -> None:
        self.response = _Response(text)
        self.alias = "judge-alias"
        self.retry_count = 0
        self.fallback_from = None


class _Gateway:
    """最小的 gateway 替身：记录 ChatCall，按顺序回固定文本。

    `texts` 给多条时逐次弹出（用最后一条兜底），用来测"第一次格式坏了、
    补救那次好了"这条路径。
    """

    def __init__(self, text: str | tuple[str, ...]) -> None:
        from agent_framework.config import load_catalog

        self.catalog = load_catalog()
        self.calls: list[object] = []
        self._texts = (text,) if isinstance(text, str) else tuple(text)

    async def chat(self, call: object) -> _Outcome:
        self.calls.append(call)

        index = min(len(self.calls) - 1, len(self._texts) - 1)

        return _Outcome(self._texts[index])


async def test_llm_judge_uses_strong_route_and_temperature_zero() -> None:
    gateway = _Gateway(_payload())
    judge = LLMJudge(gateway)  # type: ignore[arg-type]

    result = await judge.score(JudgeCase(id="c1", question="MCP 是什么？", answer="一套接入协议"))

    assert judge.alias == gateway.catalog.routes["strong"].primary
    assert result.available

    call = gateway.calls[0]
    assert call.model == judge.alias  # type: ignore[attr-defined]
    assert call.opts["temperature"] == 0  # type: ignore[attr-defined]
    # 判分不复用被测的 task 路由，避免"judge 用便宜档打分"
    assert call.task == "research"  # type: ignore[attr-defined]


async def test_llm_judge_degrades_after_one_retry() -> None:
    """模型两次都没按 JSON 答 → parse_error + None，且**不抛异常**。

    必须重试一次：W48 有 4/24 的失败纯粹是 rationale 里引号没转义，
    这类格式问题不该让整条样本作废。
    """

    gateway = _Gateway("这个答案挺好的，4 分吧")
    judge = LLMJudge(gateway)  # type: ignore[arg-type]

    result = await judge.score(JudgeCase(id="c1", question="q", answer="a"))

    assert not result.available
    assert result.parse_error
    assert "2 次" in result.parse_error
    assert result.overall(DEFAULT_RUBRIC) is None
    # 送了两次：首发 + 补救
    assert len(gateway.calls) == 2
    # 失败也要留下**两次**的 token 账单：否则 judge 的成本会被系统性低估
    assert result.prompt_tokens == 1400
    assert result.cost is not None


async def test_llm_judge_retry_repairs_format_without_regrading() -> None:
    """第一次 JSON 坏了、补救那次好了 → 拿到分，且补救指令只要求改格式。

    不重述评分标准的理由：重述会让模型把 rationale 全部重写一遍，
    等于花第二次全价买同一句话，还可能顺手把分数改了。
    """

    from agent_framework.llm.types import MessageRole

    broken = '{"scores": {"fact": {"score": 5, "rationale": "答案说了 "name" 字段"}, ...'
    gateway = _Gateway((broken, _payload()))
    judge = LLMJudge(gateway)  # type: ignore[arg-type]

    result = await judge.score(JudgeCase(id="c1", question="q", answer="a"))

    assert result.available
    assert result.score_of("fact") == 4
    assert result.cost is not None
    assert result.prompt_tokens == 1400

    repair = gateway.calls[1]
    messages = repair.messages  # type: ignore[attr-defined]
    # 回灌模型自己的坏输出 + 一条"只改写格式"的用户指令
    assert messages[-2].role is MessageRole.ASSISTANT
    assert messages[-2].content.startswith('{"scores"')
    assert messages[-1].role is MessageRole.USER
    assert "合法" in messages[-1].content
    # 补救轮不再重复整份 rubric（system prompt 仍只有一份）
    assert sum(1 for item in messages if item.role is MessageRole.SYSTEM) == 1


async def test_llm_judge_does_not_retry_gateway_errors() -> None:
    """网关报错不重试：重试是网关自己的职责，judge 再包一层只会放大故障。"""

    from agent_framework.llm.errors import LLMError

    class _Failing:
        def __init__(self) -> None:
            from agent_framework.config import load_catalog

            self.catalog = load_catalog()
            self.calls = 0

        async def chat(self, call: object) -> object:
            self.calls += 1
            raise LLMError("上游 503", provider="mock", status_code=503)

    gateway = _Failing()
    result = await LLMJudge(gateway).score(  # type: ignore[arg-type]
        JudgeCase(id="c1", question="q", answer="a")
    )

    assert gateway.calls == 1
    assert not result.available
    assert "调用失败" in (result.parse_error or "")


async def test_heuristic_judge_never_claims_to_be_a_llm() -> None:
    judge = HeuristicJudge()

    result = await judge.score(
        JudgeCase(id="c1", question="MCP 是什么？", answer="MCP 是模型接入工具与数据的协议")
    )

    assert result.judge_alias == "heuristic-keyword"
    assert result.available


async def test_heuristic_judge_scores_empty_answer_lowest() -> None:
    result = await HeuristicJudge().score(JudgeCase(id="c1", question="MCP 是什么？", answer="  "))

    assert {item.score for item in result.scores} == {1}


def test_build_judge_live_requires_gateway() -> None:
    """在线档缺 gateway 必须报错，不许静默退化成关键词匹配。"""

    with pytest.raises(ValueError, match="gateway"):
        build_judge(live=True, gateway=None)

    assert isinstance(build_judge(live=False), HeuristicJudge)


# --------------------------------------------------------------------------- #
# 一致性系数
# --------------------------------------------------------------------------- #


def test_kappa_is_one_on_perfect_agreement() -> None:
    values = [1, 2, 3, 4, 5, 3, 4]

    assert quadratic_weighted_kappa(values, values) == pytest.approx(1.0)
    buckets = [bucket(v) for v in values]

    assert nominal_kappa(buckets, buckets) == pytest.approx(1.0)


def test_kappa_is_zero_when_both_sides_use_one_value() -> None:
    """全给 5 分不是"一致性"，是没有区分度——返回 0 而不是 1。"""

    assert quadratic_weighted_kappa([5] * 6, [5] * 6) == 0.0


def test_weighted_kappa_punishes_far_offsets_more() -> None:
    """差 1 分和差 4 分不能同罪，这是选二次加权而非名义 kappa 的原因。"""

    # 两边都必须有变化：单边恒定会让 pe 退化到 1，kappa 在数学上无定义（返回 0）
    human = [5, 4, 3, 2, 1, 3]
    near = quadratic_weighted_kappa(human, [4, 4, 3, 2, 1, 3])
    far = quadratic_weighted_kappa(human, [1, 4, 3, 2, 1, 3])

    assert near > far > -1.0


def test_spearman_handles_ties() -> None:
    """人工标注里同一个分出现多次是常态，并列必须取平均秩。"""

    rho = spearman([1, 2, 2, 3, 4], [1.0, 2.0, 2.2, 2.8, 4.5])

    assert rho > 0.9


def test_spearman_returns_zero_when_one_side_is_constant() -> None:
    assert spearman([1, 2, 3, 4], [3.0, 3.0, 3.0, 3.0]) == 0.0


def test_stats_reject_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="长度"):
        quadratic_weighted_kappa([1, 2], [1])

    with pytest.raises(ValueError, match="长度"):
        nominal_kappa(["low"], ["low", "high"])


def test_empty_sample_raises_instead_of_zero() -> None:
    """ "没有样本"和"完全不一致"是两件事，不能都返回 0。"""

    with pytest.raises(ValueError):
        quadratic_weighted_kappa([], [])

    with pytest.raises(ValueError):
        mean_absolute_error([], [])


def test_distribution_exposes_score_pileup() -> None:
    assert distribution([4, 4, 4, 5]) == {4: 3, 5: 1}


# --------------------------------------------------------------------------- #
# 门禁：系数、可用样本数、解析失败率，三道都要过
# --------------------------------------------------------------------------- #


def _rows(pairs: list[tuple[int, float | None]]) -> list[object]:
    from evals.scripts.w4.judge_agreement import Row

    return [
        Row(
            annotation_id=f"ann-{index:02d}",
            case_id="gold-c01",
            human=human,
            judge=judge,
            judge_rounded=None if judge is None else int(round(judge)),
            rationale="" if judge is not None else "输出不是合法 JSON",
        )
        for index, (human, judge) in enumerate(pairs, start=1)
    ]


def _agreed(count: int) -> list[tuple[int, float | None]]:
    return [((index % 5) + 1, float((index % 5) + 1)) for index in range(count)]


def test_gate_passes_when_kappa_and_samples_and_failures_are_all_ok() -> None:
    from evals.scripts.w4.judge_agreement import evaluate_rows

    stats = evaluate_rows(_rows(_agreed(20)), min_kappa=0.4)  # type: ignore[arg-type]

    assert stats["passed"] is True
    assert stats["reasons"] == []
    assert stats["nominal_kappa"] == pytest.approx(1.0)


def test_gate_rejects_high_parse_failure_rate() -> None:
    """W48 现场：24 条里 4 条不可用，kappa 0.61 也**不许**算通过。

    系数只在评成了的样本上算，失败率高就是幸存者偏差——这条门禁存在的意义，
    是让"judge 通过了一致性校验"这句话必须同时交代"丢了几条"。
    """

    from evals.scripts.w4.judge_agreement import evaluate_rows

    rows = _rows(_agreed(20) + [(5, None), (4, None), (5, None), (2, None)])
    stats = evaluate_rows(rows, min_kappa=0.4)  # type: ignore[arg-type]

    assert stats["samples"] == 20
    assert stats["parse_failure_rate"] == pytest.approx(4 / 24, abs=1e-4)
    assert stats["passed"] is False
    assert any("解析失败率" in item for item in stats["reasons"])


def test_gate_counts_usable_rows_not_annotation_lines() -> None:
    """标注文件 20 行不够——真正进系数的是可用条数，`MIN_ANNOTATIONS` 必须查后者。"""

    from evals.scripts.w4.judge_agreement import evaluate_rows

    rows = _rows(_agreed(19) + [(3, None)])
    stats = evaluate_rows(rows, min_kappa=0.4)  # type: ignore[arg-type]

    assert stats["samples"] == 19
    # 失败率 5% 在阈值内，但可用样本不足 20 → 仍然不通过
    assert stats["parse_failure_rate"] == pytest.approx(0.05)
    assert stats["passed"] is False
    assert any("可用样本" in item for item in stats["reasons"])


def test_gate_rejects_low_kappa() -> None:
    from evals.scripts.w4.judge_agreement import evaluate_rows

    pairs = _agreed(20)
    flipped = [(human, float(6 - human)) for human, _ in pairs]
    stats = evaluate_rows(_rows(flipped), min_kappa=0.4)  # type: ignore[arg-type]

    assert stats["passed"] is False
    assert any("名义 kappa" in item for item in stats["reasons"])


# --------------------------------------------------------------------------- #
# rubric 已外置成文件：改文案不用改代码，但改内容必须改版本
# --------------------------------------------------------------------------- #


def test_default_rubric_comes_from_a_versioned_file() -> None:
    """版本号与指纹都必须来自文件，不能是代码里的常量。

    常量版本号的失效方式很隐蔽：两周里 `w4-v1` 对应六种内容，
    报告上的分数变化无法归因，而所有断言都还是绿的。
    """

    assert DEFAULT_RUBRIC.prompt_ref == "judge.answer-quality@w4-v1"
    assert len(DEFAULT_RUBRIC.digest) == 12
    assert DEFAULT_RUBRIC.version != ""


def test_rendered_prompt_has_no_unfilled_placeholders() -> None:
    """`{{low}}` 留在 prompt 里，模型很可能照抄进输出。

    只查 `{{名字}}` 形式：JSON 示例结尾的 `}}}` 是正常闭合，不该误报。
    """

    import re

    text = DEFAULT_RUBRIC.render()

    assert not re.search(r"\{\{\w+\}\}", text)
    assert "格式硬约束" in text
    assert "不超过 60 字" in text


def test_render_reports_undefined_variables_instead_of_half_rendering() -> None:
    rubric = Rubric(
        name="broken",
        version="v1",
        dimensions=DEFAULT_RUBRIC.dimensions,
        template="{{preamble}}\n{{typo_block}}",
    )

    with pytest.raises(ValueError, match="未定义的变量"):
        rubric.render()


def test_load_rubric_honours_prompt_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    """L1 回滚点。pin 指错必须炸——静默回落到最新版等于回滚失效。"""

    from agent_framework.prompts import PromptPinError

    from evals.judge.rubric import load_rubric

    monkeypatch.setenv("PROMPT_PINS", "judge.answer-quality@w4-v0")

    with pytest.raises(PromptPinError, match="不存在"):
        load_rubric()


def test_load_rubric_with_correct_pin_matches_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals.judge.rubric import load_rubric

    monkeypatch.setenv(
        "PROMPT_PINS", f"judge.answer-quality@{DEFAULT_RUBRIC.version}#{DEFAULT_RUBRIC.digest[:6]}"
    )

    assert load_rubric().digest == DEFAULT_RUBRIC.digest


# --------------------------------------------------------------------------- #
# P0 · 三类失败分列：业务 / 评价 / 采集
# --------------------------------------------------------------------------- #


def test_evaluate_rows_separates_three_failure_classes() -> None:
    """评价器坏掉不许被算成业务退化，采集缺口也不许折算成分数。"""

    from evals.scripts.w4.judge_agreement import evaluate_rows

    rows = _rows(_agreed(20) + [(1, None), (2, None)])
    stats = evaluate_rows(  # type: ignore[arg-type]
        rows, min_kappa=0.4, collection_gaps=2, evidence_gaps=7
    )

    # _agreed(20) 里人工分 1/2 的共 8 条；两条不可用样本不进业务失败。
    assert stats["business_failures"] == 8
    assert stats["evaluation_failures"] == 2
    assert stats["collection_gaps"] == 2
    assert stats["evidence_gaps"] == 7
    assert stats["samples"] == 20


def test_evaluate_rows_keeps_failure_counts_on_early_return() -> None:
    """样本不足 2 条的早退分支也要带同一套字段，否则报告结构会随数据量变形。"""

    from evals.scripts.w4.judge_agreement import evaluate_rows

    stats = evaluate_rows(  # type: ignore[arg-type]
        _rows([(1, 1.0)]), min_kappa=0.4, collection_gaps=1, evidence_gaps=3
    )

    assert stats["passed"] is False
    for key in (
        "business_failures",
        "evaluation_failures",
        "collection_gaps",
        "evidence_gaps",
    ):
        assert key in stats


def test_render_report_has_three_failure_section() -> None:
    from evals.scripts.w4.judge_agreement import evaluate_rows, render_report

    stats = evaluate_rows(  # type: ignore[arg-type]
        _rows(_agreed(20)), min_kappa=0.4, collection_gaps=0, evidence_gaps=10
    )
    text = render_report(
        _rows(_agreed(20)),  # type: ignore[arg-type]
        stats,
        mode="offline",
        judge_alias="heuristic-keyword",
        week="2026-W50",
    )

    assert "三类失败" in text
    assert "业务失败" in text
    assert "评价失败" in text
    assert "采集缺失" in text
    assert "证据不足：10 条" in text


def test_collect_gaps_separates_hard_and_evidence_gaps() -> None:
    """硬缺口会阻断送审；缺 references 是软缺口，只让 grounding 失去分辨力。"""

    from evals.scripts.w4.judge_agreement import collect_gaps

    annotations = [
        {"id": "a1", "case_id": "gold-c01", "answer": "ok", "human_score": 3},
        {"id": "a2", "case_id": "gold-c02", "answer": "", "human_score": 2},
        {"id": "a3", "case_id": "missing", "answer": "ok", "human_score": 1},
    ]
    golden = {
        "gold-c01": {"messages": [{"role": "user", "content": "q"}], "references": []},
        "gold-c02": {"messages": [{"role": "user", "content": "q"}], "references": []},
    }
    gaps = collect_gaps(annotations, golden)

    assert any("answer 为空" in item for item in gaps["hard"])
    assert any("不在 golden" in item for item in gaps["hard"])
    assert gaps["evidence"] == ["gold-c01", "gold-c02"]
