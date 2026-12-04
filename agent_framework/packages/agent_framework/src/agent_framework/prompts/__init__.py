"""Prompt 资产治理（W12）。

框架只提供**机制**，不内置任何 prompt 内容：资产在仓库根 `prompts/`，
业务侧与评测侧共用同一个 `PromptRegistry`。

为什么放在框架包里而不是 `evals/` 下：`runtime/assets.py` 要给六类资产
各算一个版本，prompt 那一类必须能读到真实的模板文件。让框架反向依赖
`evals/` 会把评测脚本变成生产依赖——那条依赖一旦建立，就再也拆不掉。
"""

from agent_framework.prompts.registry import (
    DEFAULT_ROOT_ENV,
    NON_ASSET_NAMES,
    PIN_ENV,
    PROMPT_SCENES,
    DuplicateVersion,
    PromptDigestMismatch,
    PromptDoc,
    PromptError,
    PromptFormatError,
    PromptPinError,
    PromptRegistry,
    apply_pins,
    bind_observability,
    discover_root,
    env_pins,
    fingerprint,
    is_asset,
)

__all__ = [
    "DEFAULT_ROOT_ENV",
    "NON_ASSET_NAMES",
    "PIN_ENV",
    "PROMPT_SCENES",
    "DuplicateVersion",
    "PromptDigestMismatch",
    "PromptDoc",
    "PromptError",
    "PromptFormatError",
    "PromptPinError",
    "PromptRegistry",
    "apply_pins",
    "bind_observability",
    "discover_root",
    "env_pins",
    "fingerprint",
    "is_asset",
]
