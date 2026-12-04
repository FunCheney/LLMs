"""`python -m agent_framework.prompts` 的入口。

单独一个 `__main__` 模块，是因为把 CLI 写在 `registry.py` 里会触发
runpy 的 "found in sys.modules" 警告：包 `__init__` 已经 import 了 registry，
再 `-m registry` 等于执行第二遍。
"""

from agent_framework.prompts.registry import main

raise SystemExit(main())
