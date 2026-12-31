"""Base class establishing a uniform agent contract.

Every agent exposes a single ``run(**inputs) -> dict`` method with an explicitly
documented input/output contract in its docstring. Agents are deliberately thin
and composable; the :class:`~app.agents.orchestrator.Orchestrator` wires them
together into the full pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from app.logging_config import get_logger


class BaseAgent(ABC):
    """Abstract base class for all agents."""

    #: Short agent name used in logs and evidence provenance.
    name: str = "base_agent"

    def __init__(self) -> None:
        self.logger = get_logger(f"agent.{self.name}")

    @abstractmethod
    def run(self, **inputs: Any) -> Dict[str, Any]:
        """Execute the agent's step and return a serialisable dict."""
        raise NotImplementedError

    def __call__(self, **inputs: Any) -> Dict[str, Any]:
        self.logger.debug("running with inputs: %s", list(inputs.keys()))
        return self.run(**inputs)
