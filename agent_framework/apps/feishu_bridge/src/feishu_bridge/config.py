"""桥接服务配置：全部来自环境变量，不落配置文件、不硬编码凭证。

刻意不 import `lark_oapi`：配置读取应当只依赖标准库，这样即使没装飞书 SDK
也能导入本模块跑单测、检查配置。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

# 框架 /v1/agent/tasks 对 session_id / run_id 的约束：^[A-Za-z0-9_-]{1,64}$
_ID_ALLOWED = re.compile(r"[^A-Za-z0-9_-]")


def safe_id(raw: str | None, *, fallback: str = "feishu") -> str:
    """把飞书侧任意字符串洗成框架合法 id（1–64 位 [A-Za-z0-9_-]）。

    飞书 chat_id / open_id / event_id 绝大多数时候本就合法，但桥接层不能假设
    上游永远守规矩——发一个非法字符过去会变成 422，用户却只看到机器人没回。
    """
    cleaned = _ID_ALLOWED.sub("_", raw or "")[:64].strip("_")
    return cleaned or fallback


@dataclass(frozen=True, slots=True)
class BridgeConfig:
    """长连接桥接所需的全部配置。"""

    app_id: str
    app_secret: str
    # 框架服务地址。本地默认 :8000；docker compose 里是 http://agent-server:8000
    framework_base_url: str = "http://127.0.0.1:8000"
    # 框架 AUTH_MODE=key 时必填，对应 API_KEYS 中的一把 key；off 时留空即可。
    framework_api_key: str = ""
    # 飞书域名：国内 open.feishu.cn，国际 larksuite.com
    domain: str = "https://open.feishu.cn"
    # 提交任务后轮询 /v1/tasks/{id} 的间隔与最长等待
    poll_interval: float = 0.5
    poll_timeout: float = 180.0
    # 按 event_id 去重的容量（飞书失败会重推同一事件）
    dedupe_size: int = 1024
    # 群聊是否只处理 @机器人 的消息（强烈建议 True，避免群里每条消息都烧 token）
    group_mention_only: bool = True
    # 可选：机器人自身 open_id。配了之后群聊 @ 判断走精确匹配（否则看 mentions 非空）
    bot_open_id: str = ""
    # SDK 日志级别：DEBUG / INFO / WARNING / ERROR
    log_level: str = "INFO"
    # 单次 HTTP 请求超时（秒），只用于提交与轮询，不含 agent 执行时长
    http_timeout: float = 10.0

    @classmethod
    def from_env(cls) -> BridgeConfig:
        """从环境变量装载；缺飞书凭证时直接报错，不静默启动一个连不上的客户端。"""
        app_id = os.environ.get("FEISHU_APP_ID", "").strip()
        app_secret = os.environ.get("FEISHU_APP_SECRET", "").strip()
        if not app_id or not app_secret:
            raise ValueError(
                "缺少飞书凭证：请设置 FEISHU_APP_ID 与 FEISHU_APP_SECRET"
            )

        def _float(name: str, default: float) -> float:
            try:
                return float(os.environ.get(name, str(default)))
            except ValueError as exc:
                raise ValueError(f"{name} 必须是数字") from exc

        def _int(name: str, default: int) -> int:
            try:
                return int(os.environ.get(name, str(default)))
            except ValueError as exc:
                raise ValueError(f"{name} 必须是整数") from exc

        return cls(
            app_id=app_id,
            app_secret=app_secret,
            framework_base_url=os.environ.get(
                "FRAMEWORK_BASE_URL", "http://127.0.0.1:8000"
            ).rstrip("/"),
            framework_api_key=os.environ.get("FRAMEWORK_API_KEY", "").strip(),
            domain=os.environ.get("FEISHU_DOMAIN", "https://open.feishu.cn").rstrip("/"),
            poll_interval=_float("FEISHU_POLL_INTERVAL", 0.5),
            poll_timeout=_float("FEISHU_POLL_TIMEOUT", 180.0),
            dedupe_size=_int("FEISHU_DEDUPE_SIZE", 1024),
            group_mention_only=os.environ.get("FEISHU_GROUP_MENTION_ONLY", "true").lower()
            != "false",
            bot_open_id=os.environ.get("FEISHU_BOT_OPEN_ID", "").strip(),
            log_level=os.environ.get("FEISHU_LOG_LEVEL", "INFO").upper(),
            http_timeout=_float("FEISHU_HTTP_TIMEOUT", 10.0),
        )

    @property
    def framework_headers(self) -> dict[str, str]:
        """调用框架时的请求头；key 为空时不带（对应 AUTH_MODE=off）。"""
        return {"X-API-Key": self.framework_api_key} if self.framework_api_key else {}
