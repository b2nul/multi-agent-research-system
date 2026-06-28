"""
OrchestratorAgent
=================
Multi-agent research pipeline using a **Parallel + Verify → Synthesise** pattern:

    ┌─────────────────────────────────────────────────────────┐
    │                     User Query                          │
    └──────────────────────────┬──────────────────────────────┘
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
          Researcher                     Researcher (2)        ← parallel
          (broad facts)             (alternative angle)
               │                               │
               └───────────────┬───────────────┘
                               ▼
                           Analyst                             ← structured analysis
                               │
                       ┌───────┴───────┐
                       ▼               ▼
                 Fact-Checker      Fact-Checker (2)            ← parallel verification
                       │               │
                       └───────┬───────┘
                               ▼
                            Writer                             ← final polished report
                               │
                               ▼
                        Final Report

Teaches:
- asyncio.gather for parallel agent execution
- Typed inter-agent payloads
- Confidence-gated retry (re-research if analyst confidence is "low")
- Cost aggregation across the whole pipeline
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field

import structlog

from src.agent.base import BaseAgent
from src.agent.prompts import (
    ANALYST_SYSTEM_PROMPT,
    FACT_CHECKER_SYSTEM_PROMPT,
    ORCHESTRATOR_SYSTEM_PROMPT,
    RESEARCHER_SYSTEM_PROMPT,
    WRITER_SYSTEM_PROMPT,
)
from src.config import settings
from src.tools.search_tool import ReadWebpageTool, SearchWebTool

logger = structlog.get_logger()


# ── Payload types ──────────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    """The final output of the full orchestration pipeline."""
    report: str
    query: str
    total_cost_usd: float
    total_steps: int
    agents_used: list[str]
    elapsed_s: float
    metadata: dict = field(default_factory=dict)


# ── Helper: safe JSON parse ────────────────────────────────────────────────────

def _try_parse_json(text: str) -> dict | None:
    """Attempt to parse agent output as JSON; return None on failure."""
    try:
        return json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        return None


# ── Agent factory ──────────────────────────────────────────────────────────────

def _make_agent(role: str, system_prompt: str, with_tools: bool = True) -> BaseAgent:
    search_tools = [SearchWebTool(), ReadWebpageTool()] if with_tools else []
    return BaseAgent(
        model=settings.model_name,
        max_steps=settings.max_steps,
        agent_name=role,
        system_prompt=system_prompt,
        tools=search_tools,
        verbose=True,
    )


# ── OrchestratorAgent ─────────────────────────────────────────────────────────

class OrchestratorAgent:
    """
    Coordinates the full research pipeline.

    Parameters
    ----------
    model:        Override the default LLM.
    max_retries:  Number of times to re-research if analyst confidence is low.
    """

    def __init__(
        self,
        model: str | None = None,
        max_retries: int = 1,
    ) -> None:
        self.model = model or settings.model_name
        self.max_retries = max_retries

    # ── Public entry-point ─────────────────────────────────────────────────────

    async def run(self, query: str) -> PipelineResult:
        """Execute the full research pipeline and return a PipelineResult."""
        start = time.perf_counter()
        total_cost: float = 0.0
        total_steps: int = 0
        agents_used: list[str] = []

        logger.info("orchestrator_start", query=query[:120])

        for attempt in range(1, self.max_retries + 2):  # +2 so range covers retries
            logger.info("pipeline_attempt", attempt=attempt)

            # ── Phase 1: Parallel Research ─────────────────────────────────────
            research_results = await self._phase_research(query)
            for r in research_results:
                total_cost  += r.get("total_cost_usd", 0)
                total_steps += r.get("steps", 0)
                agents_used.append(r["agent"])

            combined_research = self._merge_research(research_results)

            # ── Phase 2: Analysis ──────────────────────────────────────────────
            analysis_result = await self._phase_analysis(query, combined_research)
            total_cost  += analysis_result.get("total_cost_usd", 0)
            total_steps += analysis_result.get("steps", 0)
            agents_used.append(analysis_result["agent"])

            analysis_data = _try_parse_json(analysis_result["output"]) or {}
            confidence = analysis_data.get("confidence", "medium")

            if confidence == "low" and attempt <= self.max_retries:
                logger.warning(
                    "low_confidence_retry",
                    attempt=attempt,
                    confidence=confidence,
                )
                continue  # Re-research with a refined query

            break  # Confidence is acceptable — proceed

        # ── Phase 3: Parallel Fact-Checking ───────────────────────────────────
        fact_check_results = await self._phase_fact_check(
            query, combined_research, analysis_result["output"]
        )
        for r in fact_check_results:
            total_cost  += r.get("total_cost_usd", 0)
            total_steps += r.get("steps", 0)
            agents_used.append(r["agent"])

        combined_fact_check = self._merge_fact_checks(fact_check_results)

        # ── Phase 4: Writing ───────────────────────────────────────────────────
        writer_result = await self._phase_write(
            query,
            combined_research,
            analysis_result["output"],
            combined_fact_check,
        )
        total_cost  += writer_result.get("total_cost_usd", 0)
        total_steps += writer_result.get("steps", 0)
        agents_used.append(writer_result["agent"])

        elapsed = round(time.perf_counter() - start, 2)

        logger.info(
            "orchestrator_complete",
            elapsed_s=elapsed,
            total_cost_usd=round(total_cost, 6),
            total_steps=total_steps,
        )

        return PipelineResult(
            report=writer_result["output"],
            query=query,
            total_cost_usd=round(total_cost, 6),
            total_steps=total_steps,
            agents_used=agents_used,
            elapsed_s=elapsed,
            metadata={
                "analysis_confidence": confidence,
                "fact_check_reliability": self._extract_reliability(fact_check_results),
            },
        )

    # ── Phase implementations ──────────────────────────────────────────────────

    async def _phase_research(self, query: str) -> list[dict]:
        """
        Two researchers run in parallel — one broad, one focused on recent data.
        """
        researcher_1 = _make_agent("Researcher-1", RESEARCHER_SYSTEM_PROMPT)
        researcher_2 = _make_agent("Researcher-2", RESEARCHER_SYSTEM_PROMPT)

        prompt_1 = f"Research this topic thoroughly: {query}"
        prompt_2 = (
            f"Research the latest developments, statistics, and expert opinions on: {query}. "
            "Focus on data from the past 12 months."
        )

        results = await asyncio.gather(
            researcher_1.run(prompt_1),
            researcher_2.run(prompt_2),
            return_exceptions=True,
        )

        # Filter out exceptions gracefully
        good: list[dict] = []
        for i, r in enumerate(results, 1):
            if isinstance(r, Exception):
                logger.error(f"researcher_{i}_failed", error=str(r))
                good.append({"agent": f"Researcher-{i}", "output": "", "total_cost_usd": 0, "steps": 0})
            else:
                good.append(r)  # type: ignore[arg-type]
        return good

    async def _phase_analysis(self, query: str, research: str) -> dict:
        analyst = _make_agent("Analyst", ANALYST_SYSTEM_PROMPT, with_tools=False)
        prompt = (
            f"Original query: {query}\n\n"
            f"Research notes:\n{research}\n\n"
            "Produce a structured analysis."
        )
        return await analyst.run(prompt)

    async def _phase_fact_check(
        self, query: str, research: str, analysis: str
    ) -> list[dict]:
        """
        Two fact-checkers run in parallel to cross-verify independently.
        """
        checker_1 = _make_agent("FactChecker-1", FACT_CHECKER_SYSTEM_PROMPT)
        checker_2 = _make_agent("FactChecker-2", FACT_CHECKER_SYSTEM_PROMPT)

        base_prompt = (
            f"Query: {query}\n\n"
            f"Research:\n{research[:3000]}\n\n"  # Truncate to keep context manageable
            f"Analysis:\n{analysis[:2000]}\n\n"
            "Verify the key claims."
        )

        results = await asyncio.gather(
            checker_1.run(base_prompt),
            checker_2.run(base_prompt + " Focus on statistics and numerical claims."),
            return_exceptions=True,
        )

        good: list[dict] = []
        for i, r in enumerate(results, 1):
            if isinstance(r, Exception):
                logger.error(f"fact_checker_{i}_failed", error=str(r))
                good.append({"agent": f"FactChecker-{i}", "output": "{}", "total_cost_usd": 0, "steps": 0})
            else:
                good.append(r)  # type: ignore[arg-type]
        return good

    async def _phase_write(
        self,
        query: str,
        research: str,
        analysis: str,
        fact_check: str,
    ) -> dict:
        writer = _make_agent("Writer", WRITER_SYSTEM_PROMPT, with_tools=False)
        prompt = (
            f"Write a comprehensive research report on: **{query}**\n\n"
            f"## Research Notes\n{research[:4000]}\n\n"
            f"## Analysis\n{analysis[:2000]}\n\n"
            f"## Fact-Check Results\n{fact_check[:2000]}\n\n"
            "Produce the final polished report."
        )
        return await writer.run(prompt)

    # ── Merge helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _merge_research(results: list[dict]) -> str:
        parts = []
        for r in results:
            if r.get("output"):
                parts.append(f"### {r['agent']}\n{r['output']}")
        return "\n\n".join(parts)

    @staticmethod
    def _merge_fact_checks(results: list[dict]) -> str:
        parts = []
        for r in results:
            if r.get("output"):
                parts.append(f"### {r['agent']}\n{r['output']}")
        return "\n\n".join(parts)

    @staticmethod
    def _extract_reliability(fact_check_results: list[dict]) -> str:
        for r in fact_check_results:
            data = _try_parse_json(r.get("output", ""))
            if data and "overall_reliability" in data:
                return data["overall_reliability"]
        return "unknown"