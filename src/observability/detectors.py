"""
LoopDetector: three-strategy loop detection for ReAct agents.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from rapidfuzz import fuzz


@dataclass
class LoopCheckResult:
    is_looping: bool
    strategy: str = ""
    message: str = ""


@dataclass
class LoopDetector:
    stagnation_window: int = 5
    stagnation_threshold: int = 4
    fuzzy_threshold: float = 90.0

    _history: deque = field(default_factory=lambda: deque(maxlen=20))
    _last_call: tuple[str, str] | None = field(default=None, init=False)

    def check_tool_call(self, tool_name: str, arguments_str: str) -> LoopCheckResult:
        current = (tool_name, arguments_str)

        # 1. Exact duplicate
        if self._last_call == current:
            return LoopCheckResult(
                is_looping=True,
                strategy="exact",
                message=(
                    f"Tool '{tool_name}' was called with identical arguments twice in a row. "
                    "Try a different approach or return the existing result."
                ),
            )

        # 2. Fuzzy duplicate
        if self._last_call and self._last_call[0] == tool_name:
            similarity = fuzz.ratio(self._last_call[1], arguments_str)
            if similarity >= self.fuzzy_threshold:
                return LoopCheckResult(
                    is_looping=True,
                    strategy="fuzzy",
                    message=(
                        f"Tool '{tool_name}' was called with very similar arguments "
                        f"({similarity:.0f}% match). Avoid repeating near-identical queries."
                    ),
                )

        # 3. Stagnation
        self._history.append(tool_name)
        window = list(self._history)[-self.stagnation_window:]
        if (
            len(window) >= self.stagnation_threshold
            and window.count(tool_name) >= self.stagnation_threshold
        ):
            return LoopCheckResult(
                is_looping=True,
                strategy="stagnation",
                message=(
                    f"Tool '{tool_name}' was called {window.count(tool_name)} times "
                    f"in the last {self.stagnation_window} steps. "
                    "Consider synthesising what you already know."
                ),
            )

        self._last_call = current
        return LoopCheckResult(is_looping=False)

    def reset(self) -> None:
        self._history.clear()
        self._last_call = None