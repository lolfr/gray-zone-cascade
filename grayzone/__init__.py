"""grayzone — deterministic-first decision cascades where the LLM only sees the gray zone."""
from .core import Abstain, Cascade, Decision, Result, Stage, Step, jsonl_journal
from .llm import (DisabledLLM, LLMClassifierStage, OpenAICompatibleClient, ScriptedLLM,
                  client_from_env)
from .shadow import ShadowRunner, agreement_report

__all__ = ["Abstain", "Cascade", "Decision", "Result", "Stage", "Step", "jsonl_journal",
           "DisabledLLM", "LLMClassifierStage", "OpenAICompatibleClient", "ScriptedLLM",
           "client_from_env", "ShadowRunner", "agreement_report"]
__version__ = "0.1.0"
