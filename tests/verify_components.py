"""
verify_components.py
====================
Smoke-tests every component of the multi-agent system without making real LLM calls.

Run with:
    uv run python tests/verify_components.py
"""

from __future__ import annotations

import asyncio
import sys
import json
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))


def section(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print("─" * 60)


def ok(msg: str) -> None:
    print(f"  ✓  {msg}")


def fail(msg: str) -> None:
    print(f"  ✗  {msg}")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
section("1. Config")
try:
    from src.config import settings
    ok(f"Settings loaded  (model={settings.model_name}, max_steps={settings.max_steps})")
except Exception as e:
    fail(f"config import failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
section("2. Exceptions")
try:
    from src.exceptions import (
        AgentError, MaxStepsExceeded, ToolNotFound, LoopDetected, OrchestratorError
    )
    e = MaxStepsExceeded(10)
    assert "10" in str(e)
    ok("All custom exceptions importable and functional")
except Exception as e:
    fail(f"exceptions failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
section("3. Logger")
try:
    from src.logger import configure_logging
    configure_logging()
    ok("configure_logging() ran without error")
except Exception as e:
    fail(f"logger failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
section("4. Observability — @observe decorator")
try:
    from src.observability.observe import observe, propagate_attributes

    @observe(name="test_span", as_type="test")
    async def _dummy(x: int) -> int:
        return x * 2

    result = asyncio.run(_dummy(21))
    assert result == 42
    ok("@observe decorator wraps coroutines correctly")
    ok("propagate_attributes context manager importable")
except Exception as e:
    fail(f"observe failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
section("5. LoopDetector")
try:
    from src.observability.detectors import LoopDetector

    ld = LoopDetector()

    # First call — fine
    r1 = ld.check_tool_call("search_web", '{"query": "hello"}')
    assert not r1.is_looping, "first call should not trigger loop"

    # Exact duplicate
    r2 = ld.check_tool_call("search_web", '{"query": "hello"}')
    assert r2.is_looping and r2.strategy == "exact"

    ld.reset()

    # Fuzzy duplicate
    ld.check_tool_call("search_web", '{"query": "hello world"}')
    r3 = ld.check_tool_call("search_web", '{"query": "hello world!"}')
    assert r3.is_looping and r3.strategy == "fuzzy"

    ok("Exact loop detection ✓")
    ok("Fuzzy loop detection ✓")
except Exception as e:
    fail(f"LoopDetector failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
section("6. Tools")
try:
    from src.tools.registry import Tool, ToolRegistry
    from src.tools.search_tool import SearchWebTool, ReadWebpageTool

    st = SearchWebTool()
    rw = ReadWebpageTool()

    schema = st.to_openai_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "search_web"

    registry = ToolRegistry()
    registry.register(st)
    registry.register(rw)
    assert "search_web" in registry
    assert registry.get("read_webpage") is rw

    ok("SearchWebTool schema valid")
    ok("ReadWebpageTool registered")
    ok("ToolRegistry get/contains works")
except Exception as e:
    fail(f"Tools failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
section("7. BaseAgent construction (no LLM call)")
try:
    from src.agent.base import BaseAgent
    from src.tools.search_tool import SearchWebTool

    agent = BaseAgent(
        model="gpt-4o-mini",
        max_steps=5,
        agent_name="TestAgent",
        tools=[SearchWebTool()],
    )
    assert agent.model == "gpt-4o-mini"
    assert len(agent.tools_schema) == 1
    assert agent.tools_schema[0]["function"]["name"] == "search_web"
    ok(f"BaseAgent constructed  (tools={[t['function']['name'] for t in agent.tools_schema]})")
except Exception as e:
    fail(f"BaseAgent construction failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
section("8. Prompts")
try:
    from src.agent.prompts import (
        DEFAULT_SYSTEM_PROMPT,
        RESEARCHER_SYSTEM_PROMPT,
        ANALYST_SYSTEM_PROMPT,
        FACT_CHECKER_SYSTEM_PROMPT,
        WRITER_SYSTEM_PROMPT,
        ORCHESTRATOR_SYSTEM_PROMPT,
    )
    for name, p in [
        ("DEFAULT", DEFAULT_SYSTEM_PROMPT),
        ("RESEARCHER", RESEARCHER_SYSTEM_PROMPT),
        ("ANALYST", ANALYST_SYSTEM_PROMPT),
        ("FACT_CHECKER", FACT_CHECKER_SYSTEM_PROMPT),
        ("WRITER", WRITER_SYSTEM_PROMPT),
        ("ORCHESTRATOR", ORCHESTRATOR_SYSTEM_PROMPT),
    ]:
        assert len(p) > 50, f"{name} prompt seems too short"
        ok(f"{name}_SYSTEM_PROMPT ({len(p)} chars)")
except Exception as e:
    fail(f"Prompts failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
section("9. OrchestratorAgent construction (no LLM call)")
try:
    from src.agent.orchestration import OrchestratorAgent
    orch = OrchestratorAgent(max_retries=1)
    assert orch.max_retries == 1
    ok(f"OrchestratorAgent constructed  (model={orch.model})")
except Exception as e:
    fail(f"OrchestratorAgent construction failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
section("10. CLI import")
try:
    from src.main import app
    ok("Typer CLI app importable")
except Exception as e:
    fail(f"CLI import failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'═' * 60}")
print("  All components verified successfully! 🎉")
print(f"  Next: add your OPENAI_API_KEY to .env then run:")
print("    uv run python -m src.main \"Compare LLMs\"")
print(f"{'═' * 60}\n")