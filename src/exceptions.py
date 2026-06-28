"""Custom exceptions for the multi-agent research system."""


class AgentError(Exception):
    """Base class for agent errors."""


class MaxStepsExceeded(AgentError):
    def __init__(self, steps: int):
        super().__init__(f"Agent exceeded maximum steps ({steps}).")
        self.steps = steps


class ToolNotFound(AgentError):
    def __init__(self, tool_name: str):
        super().__init__(f"Tool '{tool_name}' not found.")
        self.tool_name = tool_name


class LoopDetected(AgentError):
    def __init__(self, message: str):
        super().__init__(f"Loop detected: {message}")


class TokenBudgetExceeded(AgentError):
    def __init__(self, message: str = "Token budget exceeded."):
        super().__init__(message)


class OrchestratorError(AgentError):
    """Raised for errors in the orchestration layer."""