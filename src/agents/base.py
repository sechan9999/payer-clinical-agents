"""Shared agent scaffolding: every agent holds a Guardrail and routes its outputs
through it, so the governance contract is uniform across the platform.
"""
from __future__ import annotations

from ..governance import Guardrail, HumanQueue


class BaseAgent:
    name = "base"

    def __init__(self, guardrail: Guardrail | None = None):
        self.guardrail = guardrail or Guardrail()

    @property
    def human_queue(self) -> HumanQueue:
        return self.guardrail.queue

    @property
    def evidence_log(self):
        return self.guardrail.log
