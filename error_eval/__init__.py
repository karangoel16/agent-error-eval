"""Sandbox checkout harness: does error design change payment outcomes?

Implements the Section 6 evaluation from "When Agents Read Errors"
(IEEE Software submission): two conditions differing ONLY in the error
payload, five Table 2 scenarios, financial metrics, pass@1 / pass@5.
"""

from .agent import Agent, AgentContext, RuleBasedAgent
from .llm_adapter import LLMAgentAdapter, build_user_message, parse_action
from .runner import run_pilot, run_task, summarize
from .scenarios import SCENARIOS, Task, make_tasks

__all__ = ["Agent", "AgentContext", "RuleBasedAgent", "LLMAgentAdapter",
           "build_user_message", "parse_action", "run_pilot", "run_task",
           "summarize", "SCENARIOS", "Task", "make_tasks"]
