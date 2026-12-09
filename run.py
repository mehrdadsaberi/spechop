"""Answer one question sequentially and with SpecHop, and print both trajectories.

    python run.py "Where was the director of the film Breakup Buddies born?"
    python run.py --preset local "..."          # local vLLM servers (scripts/serve_vllm.sh)
"""
import argparse
import asyncio
import json

from spechop import run_sequential, run_spechop
from spechop.presets import add_agent_args, build_agent, close_agent


def show(r):
    """Print one run's trajectory and verifier decisions."""
    print(f"\n== {r.mode}: {r.wall_time_s:.2f}s, answer: {r.answer!r}")
    for i, h in enumerate(r.hops, 1):
        tag = "" if h.accepted is None else ("  [speculation accepted]" if h.accepted
                                              else f"  [speculation rejected: {h.spec_answer!r}]")
        print(f"  {i}. {h.subquery}\n     -> {h.answer}{tag}")


async def main():
    """Parse options, run the question in the chosen mode(s), and print the results."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--mode", choices=["both", "sequential", "spechop"], default="both")
    p.add_argument("--json", action="store_true", help="print full results as JSON")
    add_agent_args(p)
    args = p.parse_args()
    agent = build_agent(args)
    try:
        results = []
        if args.mode in ("both", "sequential"):
            results.append(await run_sequential(agent, args.question, max_hops=args.max_hops))
            if hasattr(agent.search, "drain"):
                await agent.search.drain()
        if args.mode in ("both", "spechop"):
            results.append(await run_spechop(agent, args.question, max_hops=args.max_hops,
                                             max_threads=args.max_threads, verifier=args.verifier))
    finally:
        await close_agent(agent)
    for r in results:
        print(json.dumps(r.to_dict(), indent=2)) if args.json else show(r)
    if len(results) == 2:
        print(f"\nSpecHop / sequential wall-clock: {results[1].wall_time_s / results[0].wall_time_s:.2f}"
              "  (one run each, sequential first: noisy; use benchmark.py for a real measurement)")


if __name__ == "__main__":
    asyncio.run(main())
