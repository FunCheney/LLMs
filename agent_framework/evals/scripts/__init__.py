"""评测脚本包根：每周一个子包，跨周复用走绝对导入。

入口仍可用 `python evals/scripts/wN/xxx.py` 直接跑；
子包标记让 `from evals.scripts.wN.xxx import ...` 在测试与脚本里都稳定。
"""
