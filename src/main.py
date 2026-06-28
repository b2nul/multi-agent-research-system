"""
CLI entry-point for the multi-agent research system.

Usage
-----
    uv run python -m src.main "Compare GPT-4o vs Claude 3.5"
    uv run python -m src.main --query "Latest breakthroughs in fusion energy" --output report.md
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.agent.orchestration import OrchestratorAgent
from src.logger import configure_logging

app = typer.Typer(
    name="research",
    help="Multi-agent research system — powered by ReAct agents.",
    add_completion=False,
)
console = Console()


@app.command()
def research(
    query: str = typer.Argument(..., help="The research question to investigate."),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Save the final report to this file path."
    ),
    model: str = typer.Option(
        None, "--model", "-m", help="Override the LLM model (e.g. gpt-4o)."
    ),
    retries: int = typer.Option(
        1, "--retries", "-r", help="Max re-research attempts if confidence is low."
    ),
) -> None:
    """Run the full multi-agent research pipeline on QUERY."""
    configure_logging()

    console.print(
        Panel.fit(
            f"[bold cyan]Research Query[/bold cyan]\n{query}",
            border_style="cyan",
        )
    )

    async def _run() -> None:
        orchestrator = OrchestratorAgent(model=model, max_retries=retries)

        with console.status("[bold green]Running research pipeline…[/bold green]"):
            result = await orchestrator.run(query)

        # ── Print report ──────────────────────────────────────────────────────
        console.print("\n")
        console.print(Markdown(result.report))

        # ── Print metadata table ──────────────────────────────────────────────
        table = Table(title="Pipeline Summary", style="dim")
        table.add_column("Metric",  style="bold")
        table.add_column("Value")

        table.add_row("Agents used",       ", ".join(result.agents_used))
        table.add_row("Total steps",       str(result.total_steps))
        table.add_row("Total cost (USD)",  f"${result.total_cost_usd:.6f}")
        table.add_row("Elapsed (s)",       f"{result.elapsed_s:.1f}s")
        table.add_row(
            "Analysis confidence",
            result.metadata.get("analysis_confidence", "—")
        )
        table.add_row(
            "Fact-check reliability",
            result.metadata.get("fact_check_reliability", "—")
        )

        console.print(table)

        # ── Optionally save ───────────────────────────────────────────────────
        if output:
            output.write_text(result.report, encoding="utf-8")
            console.print(f"\n[green]Report saved to:[/green] {output}")

    asyncio.run(_run())


if __name__ == "__main__":
    app()