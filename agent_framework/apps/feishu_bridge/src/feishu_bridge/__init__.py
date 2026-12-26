"""飞书长连接桥接服务。

依赖方向单向：本包只消费 `agent_framework` 的公开 HTTP 契约，
框架不认识飞书、也不 import 本包（ADR-004）。
"""

from .config import BridgeConfig

__all__ = ["BridgeConfig"]
