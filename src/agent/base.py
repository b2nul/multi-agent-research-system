"""
BaseAgent: a ReAct agent with decorator-based observability.

Observability uses the same @observe / propagate_attributes API as production Langfuse.
Swapping to real Langfuse requires only changing the import:
    from langfuse import observe, propagate_attributes
"""

from __future__ import annotations

import asyncio
import json

import structlog
from litellm import acompletion, completion_cost
from pydantic import ValidationError

from src.agent.prompts import DEFAULT_SYSTEM_PROMPT
from src.config import settings
from src.observability.detectors import LoopDetector
from src.observability.observe import observe, propagate_attributes

logger = structlog.get_logger()


class BaseAgent:
    """
    A ReAct agent with full observability:
    - Decorator-based tracing of every call (@observe)
    - Loop detection (exact, fuzzy, stagnation)
    - Per-run cost tracking
    - Async execution
    """

    def __init__(
        self,
        model: str | None = None,
        max_steps: int = 10,
        agent_name: str = "BaseAgent",
        verbose: bool = True,
        system_prompt: str | None = None,
        tools: list | None = None,
    ):
        self.model = model or settings.model_name
        self.max_steps = max_steps
        self.agent_name = agent_name
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.verbose = verbose

        self.tools = tools or []
        self.tools_schema = [tool.to_openai_schema() for tool in self.tools]
        self.loop_detector = LoopDetector()

    @observe(name="agent_run", as_type="agent")
    async def run(self, user_query: str) -> dict:
        with propagate_attributes(metadata={"user_query": user_query}):
            """
            Execute the ReAct (Reasoning + Acting) loop.

            Flow:
              1. Build initial message history: system prompt + user query.
              2. Loop up to self.max_steps:
                 a. Call LLM with tools.
                 b. Accumulate token cost.
                 c. No tool calls → extract final answer and return.
                 d. Tool calls → execute each, append results, continue.
              3. If max_steps exhausted, return best effort from last message.
            """
            # ── 1. Initialise history ─────────────────────────────────────────
            messages: list[dict] = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user",   "content": user_query},
            ]

            total_cost: float = 0.0
            total_input_tokens: int = 0
            total_output_tokens: int = 0
            steps_taken: int = 0

            logger.info(
                "agent_run_start",
                agent=self.agent_name,
                model=self.model,
                query=user_query[:120],
            )

            # ── 2. ReAct loop ─────────────────────────────────────────────────
            for step in range(1, self.max_steps + 1):
                steps_taken = step

                if self.verbose:
                    logger.info("react_step", agent=self.agent_name, step=step)

                # ── 2a. Call the LLM ─────────────────────────────────────────
                call_kwargs: dict = dict(
                    model=self.model,
                    messages=messages,
                )
                if self.tools_schema:
                    call_kwargs["tools"] = self.tools_schema
                    call_kwargs["tool_choice"] = "auto"

                response = await acompletion(**call_kwargs)

                # ── 2b. Track cost ────────────────────────────────────────────
                try:
                    step_cost = completion_cost(completion_response=response)
                    total_cost += step_cost or 0.0
                except Exception:
                    step_cost = 0.0

                usage = getattr(response, "usage", None)
                if usage:
                    total_input_tokens  += getattr(usage, "prompt_tokens",     0)
                    total_output_tokens += getattr(usage, "completion_tokens",  0)

                assistant_message = response.choices[0].message

                # ── 2c. Final answer (no tool calls) ──────────────────────────
                tool_calls = getattr(assistant_message, "tool_calls", None) or []

                if not tool_calls:
                    final_text = assistant_message.content or ""
                    logger.info(
                        "agent_run_complete",
                        agent=self.agent_name,
                        steps=steps_taken,
                        total_cost_usd=round(total_cost, 6),
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                    )
                    return {
                        "output": final_text,
                        "agent": self.agent_name,
                        "steps": steps_taken,
                        "total_cost_usd": round(total_cost, 6),
                        "input_tokens": total_input_tokens,
                        "output_tokens": total_output_tokens,
                    }

                # ── 2d. Tool calls: append assistant turn, execute, append results ──
                # Append assistant message (with tool_calls) to history.
                messages.append(assistant_message.model_dump(exclude_unset=True))

                for tc in tool_calls:
                    tool_name = tc.function.name
                    try:
                        arguments = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        arguments = {}

                    if self.verbose:
                        logger.info(
                            "tool_invoke",
                            agent=self.agent_name,
                            tool=tool_name,
                            step=step,
                        )

                    tool_result = await self._execute_tool(tool_name, arguments)

                    # Append tool result in OpenAI format.
                    messages.append({
                        "role":         "tool",
                        "tool_call_id": tc.id,
                        "name":         tool_name,
                        "content":      str(tool_result),
                    })

            # ── 3. Max steps exhausted ────────────────────────────────────────
            logger.warning(
                "max_steps_exceeded",
                agent=self.agent_name,
                steps=self.max_steps,
            )
            # Return whatever the last assistant text was (graceful degradation).
            last_content = ""
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    last_content = msg.get("content") or ""
                    break

            return {
                "output": last_content or "Max steps reached without a final answer.",
                "agent": self.agent_name,
                "steps": steps_taken,
                "total_cost_usd": round(total_cost, 6),
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "warning": "max_steps_exceeded",
            }

    @observe(name="tool_call", as_type="tool")
    async def _execute_tool(self, tool_name: str, arguments: dict) -> str:
        """Registry lookup + loop detection + asyncio.to_thread + error handling."""
        # NOTE: @observe automatically captures tool_name and arguments as 'input'
        # and the return value as 'output'. We only use propagate_attributes here
        # if we need to pass session_id, user_id, or other context to child spans.

        loop_check = self.loop_detector.check_tool_call(tool_name, json.dumps(arguments))
        if loop_check.is_looping:
            logger.warning(
                "loop_detected",
                tool=tool_name,
                strategy=loop_check.strategy,
                message=loop_check.message,
            )
            return f"SYSTEM: {loop_check.message} (Detection: {loop_check.strategy})"

        tool = next((t for t in self.tools if t.name == tool_name), None)
        if not tool:
            logger.error("tool_not_found", tool=tool_name)
            return f"Error: Tool '{tool_name}' not found on this agent."

        try:
            result = str(await asyncio.to_thread(tool.execute, **arguments))
        except ValidationError as e:
            logger.warning("tool_validation_failed", tool=tool_name, error=str(e))
            result = f"Error: Tool arguments validation failed. {e}"
        except Exception as e:
            logger.error("tool_execution_failed", tool=tool_name, error=str(e))
            result = f"Error: {type(e).__name__}: {e}"

        return result