"""Ready-made model setups and the shared command-line options of run.py / benchmark.py."""
from __future__ import annotations

import argparse

from .agent import Agent
from .llm import LLM, LLMConfig
from .search import make_search

PRESETS = {
    # OpenAI API for both models (needs OPENAI_API_KEY).
    "openai": dict(
        profile="chat",
        generator=dict(model="gpt-6-luna", reasoning_effort="none"),
        speculator=dict(model="gpt-4o"),
    ),
    # Fully local: two vLLM servers started with scripts/serve_vllm.sh.
    "local": dict(
        profile="corag",
        generator=dict(model="corag/CoRAG-Llama3.1-8B-MultihopQA", base_url="http://localhost:8000/v1"),
        speculator=dict(model="meta-llama/Llama-3.1-8B-Instruct", base_url="http://localhost:8001/v1"),
    ),
}


def add_agent_args(p: argparse.ArgumentParser) -> None:
    """Add the model, search and SpecHop options shared by run.py and benchmark.py."""
    g = p.add_argument_group("agent")
    g.add_argument("--preset", choices=sorted(PRESETS), default="openai")
    g.add_argument("--search", choices=["web", "wikipedia"], default="web")
    g.add_argument("--profile", choices=["chat", "corag"], help="prompt format (default: from preset)")
    for role in ("generator", "speculator"):
        g.add_argument(f"--{role}-model", help=f"override the preset's {role} model")
        g.add_argument(f"--{role}-url", help=f"OpenAI-compatible base URL for the {role}")
        g.add_argument(f"--{role}-reasoning-effort", help="for reasoning models, e.g. none/minimal/low")
    g.add_argument("--max-hops", type=int, default=6)
    g.add_argument("--max-threads", type=int, default=None, help="max unverified hops (tool calls) ahead of the verified chain (default: unbounded)")
    g.add_argument("--verifier", choices=["overlap", "exact"], default="overlap",
                   help="overlap: token overlap, the verifier used in the paper (default); "
                        "exact: same words as the tool's answer (stricter, accepts fewer guesses)")


def build_agent(args: argparse.Namespace) -> Agent:
    """Build the agent from a preset plus any command-line overrides."""
    preset = PRESETS[args.preset]
    llms = {}
    for role in ("generator", "speculator"):
        cfg = dict(preset[role])
        if getattr(args, f"{role}_model"):
            cfg = {"model": getattr(args, f"{role}_model")}  # a new model starts from defaults
        if getattr(args, f"{role}_url"):
            cfg["base_url"] = getattr(args, f"{role}_url")
        if getattr(args, f"{role}_reasoning_effort"):
            cfg["reasoning_effort"] = getattr(args, f"{role}_reasoning_effort")
        llms[role] = LLM(LLMConfig(**cfg))
    return Agent(llms["generator"], llms["speculator"], make_search(args.search),
                 profile=args.profile or preset["profile"])


async def close_agent(agent: Agent) -> None:
    """Close the agent's model clients and search tool."""
    await agent.generator.close()
    await agent.speculator.close()
    await agent.search.close()
