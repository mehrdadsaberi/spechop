"""SpecHop: speculative execution for multi-hop tool-using agents."""
from .agent import Agent
from .llm import LLM, LLMConfig
from .search import Document, PriorityLimiter, WebSearch, WikipediaSearch, make_search
from .spechop import Hop, Result, run_sequential, run_spechop
from .verifier import VERIFIERS, verify

__all__ = ["Agent", "LLM", "LLMConfig", "Document", "PriorityLimiter", "WebSearch", "WikipediaSearch",
           "make_search", "Hop", "Result", "run_sequential", "run_spechop", "VERIFIERS", "verify"]
