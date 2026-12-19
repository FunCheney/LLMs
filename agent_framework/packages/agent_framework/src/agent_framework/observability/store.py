"""Bounded local debug storage. Ordinals are local to the retained run window."""

from collections import OrderedDict, deque
from threading import Lock

from .contracts import Execution


class NoopRecorder:
    def reserve(self, run_key: str) -> int:
        return 0

    def record(self, execution: Execution) -> None:
        pass


class InMemoryRecorder:
    def __init__(self, capacity: int = 256) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._lock = Lock()
        self._ordinals: OrderedDict[str, int] = OrderedDict()
        self._executions: deque[Execution] = deque(maxlen=capacity)

    def reserve(self, run_key: str) -> int:
        with self._lock:
            n = self._ordinals.pop(run_key, 0) + 1
            self._ordinals[run_key] = n
            if len(self._ordinals) > self._capacity:
                self._ordinals.popitem(last=False)
            return n

    def record(self, execution: Execution) -> None:
        with self._lock:
            self._executions.append(execution)

    @property
    def executions(self) -> tuple[Execution, ...]:
        with self._lock:
            return tuple(self._executions)

    def executions_of(self, run_id: str) -> tuple[Execution, ...]:
        """按 run_id 读回执行。读接口按授权后调用它，而不是直接翻内存。"""

        with self._lock:
            return tuple(e for e in self._executions if e.run_id == run_id)
