"""Measure SpecHop's real wall-clock speedup over sequential execution on a set of questions.

    python benchmark.py --n 50                       # OpenAI preset, bundled questions
    python benchmark.py --preset local --n 50        # local vLLM servers
    python benchmark.py --questions my.jsonl         # one {"question": ..., "answers": [...]} per line

Every question is run both ways, one question at a time, alternating which mode runs first so that
neither mode systematically benefits from warm caches. One untimed warm-up question runs first.
Nothing is filtered: every question counts, and failures are reported. Per-question results
(full trajectories) are written to --out.

Relative latency (lower is better) is reported two ways: the mean, i.e. total (equivalently mean)
SpecHop time / total sequential time, with a bootstrap 95% confidence interval over questions; and
the median over questions of SpecHop time / sequential time, which is less sensitive to the few
questions where a free search engine stalls for 20-30 s in one of the two runs.

    python benchmark.py --summarize results/<file>.jsonl   # reprint the summary of a saved run

Hosted LLMs and web search are not fully deterministic, so the two runs of a question can take
different paths; the share of questions where both runs asked the same sub-questions, and the
relative latency on those questions, are reported too.
"""
import argparse
import asyncio
import json
import random
import re
import statistics
import string
import time
from collections import Counter, defaultdict
from pathlib import Path

from spechop import run_sequential, run_spechop
from spechop.agent import normalize_subquery
from spechop.presets import add_agent_args, build_agent, close_agent
from spechop.verifier import is_no_info

WARMUP_QUESTION = "What is the capital of the country where the Eiffel Tower is located?"


def _norm(s: str) -> str:
    """SQuAD answer normalization: lowercase, no punctuation or articles."""
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred: str, answers: list[str]) -> tuple[float, float]:
    """Standard SQuAD-style exact match and token F1 against the best-matching gold answer."""
    best_em = best_f1 = 0.0
    p = _norm(pred).split()
    for a in answers:
        g = _norm(a).split()
        best_em = max(best_em, float(p == g))
        common = sum((Counter(p) & Counter(g)).values())
        if common:
            prec, rec = common / len(p), common / len(g)
            best_f1 = max(best_f1, 2 * prec * rec / (prec + rec))
    return best_em, best_f1


def load_questions(path: str, n: int, seed: int) -> list[dict]:
    """A seeded random sample of `n` questions from a JSONL file (all of them if n == 0)."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def rel_latency(pairs) -> float:
    """Total SpecHop time / total sequential time over (sequential, SpecHop) time pairs."""
    return sum(h for _, h in pairs) / sum(s for s, _ in pairs)


def bootstrap_ci(pairs, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of the relative latency, resampling questions."""
    rng = random.Random(seed)
    stats = sorted(rel_latency([rng.choice(pairs) for _ in pairs]) for _ in range(n_boot))
    return stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


def same_path(s, h) -> bool:
    """Whether both runs asked exactly the same sub-questions."""
    return [normalize_subquery(x.subquery) for x in s.hops] == [normalize_subquery(x.subquery) for x in h.hops]


def median_rel(pairs) -> float:
    """Median over questions of SpecHop time / sequential time."""
    return statistics.median(h / s for s, h in pairs)


def summarize(records: list[dict], out) -> None:
    """Print the summary of a run from its saved per-question records (as written to --out)."""
    ok = [r for r in records if "error" not in r]
    print(f"\nquestions: {len(ok)} ok, {len(records) - len(ok)} failed   (results: {out})")
    if not ok:
        return
    times = lambda r: (r["sequential"]["wall_time_s"], r["spechop"]["wall_time_s"])
    pairs = [times(r) for r in ok]
    lo, hi = bootstrap_ci(pairs)
    for name, i in (("sequential", 0), ("SpecHop", 1)):
        print(f"{name} wall-clock per question: mean {statistics.mean(p[i] for p in pairs):.2f}s, "
              f"median {statistics.median(p[i] for p in pairs):.2f}s")
    print(f"relative latency, mean (total SpecHop / total sequential): {rel_latency(pairs):.3f}  "
          f"(95% CI {lo:.3f}-{hi:.3f})")
    print(f"relative latency, median over questions (SpecHop / sequential): {median_rel(pairs):.3f}")

    def by(label: str, key) -> None:
        """Mean and median relative latency per group of questions."""
        groups = defaultdict(list)
        for r in ok:
            groups[key(r)].append(times(r))
        if len(groups) > 1:
            print(f"relative latency by {label} (mean / median): " + ", ".join(
                f"{k} {rel_latency(v):.3f} / {median_rel(v):.3f} (n={len(v)})" for k, v in sorted(groups.items())))

    same = [times(r) for r in ok if r["same_path"]]
    print(f"same sub-questions in both runs: {len(same)}/{len(ok)}"
          + (f", relative latency on those (mean / median): {rel_latency(same):.3f} / {median_rel(same):.3f}"
             if same else ""))
    by("which mode ran first", lambda r: f"{r['first']} first")  # the second run may profit from warm connections
    by("source", lambda r: r.get("source") or "-")
    spec_hops = [h for r in ok for h in r["spechop"]["hops"]]
    accepted, verified = sum(h["accepted"] is True for h in spec_hops), sum(h["accepted"] is not None for h in spec_hops)
    print(f"speculation acceptance rate: {accepted}/{verified} = {accepted / max(verified, 1):.3f}")
    print(f"mean peak parallel tool calls (SpecHop): "
          f"{statistics.mean(r['spechop']['peak_parallel_tool_calls'] for r in ok):.2f}")
    for name, m in (("sequential", "sequential"), ("SpecHop", "spechop")):
        calls = sum((Counter(r[m]["calls"]) for r in ok), Counter())
        cancelled = sum((Counter(r[m]["cancelled"]) for r in ok), Counter())
        hops = [h for r in ok for h in r[m]["hops"]]
        no_info = sum(is_no_info(h["answer"]) for h in hops)
        fails = sum(r.get("search_failures", {}).get(m, 0) for r in ok)
        print(f"{name}: hops/question {len(hops) / len(ok):.2f} ({no_info / max(len(hops), 1):.0%} with no information "
              f"found), search failures {fails}")
        print(f"  completed calls/question: " + ", ".join(f"{k} {v / len(ok):.2f}" for k, v in sorted(calls.items()))
              + ("   cancelled calls/question: " + ", ".join(f"{k} {v / len(ok):.2f}" for k, v in sorted(cancelled.items()))
                 if cancelled else ""))
    gold = [r for r in ok if r.get("answers")]
    if gold:
        for name, m in (("sequential", "sequential"), ("SpecHop", "spechop")):
            scores = [em_f1(r[m]["answer"], r["answers"]) for r in gold]
            print(f"{name} EM {statistics.mean(e for e, _ in scores):.3f}  F1 {statistics.mean(f for _, f in scores):.3f}")


async def main():
    """Run every question both ways, write the trajectories, and print the summary."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", default="data/questions.jsonl")
    p.add_argument("--n", type=int, default=50, help="number of questions (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="JSONL output (default: outputs/benchmark_<time>.jsonl)")
    p.add_argument("--summarize", metavar="JSONL", help="only print the summary of a saved run, run nothing")
    add_agent_args(p)
    args = p.parse_args()
    if args.summarize:
        lines = Path(args.summarize).read_text(encoding="utf-8").splitlines()
        summarize([json.loads(line) for line in lines if line.strip()], args.summarize)
        return

    rows = load_questions(args.questions, args.n, args.seed)
    out = Path(args.out or f"outputs/benchmark_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    agent = build_agent(args)
    records = []  # one dict per question, as written to `out`

    def n_failures():
        """Failed search requests so far (custom tools without a `failures` counter report 0)."""
        return getattr(agent.search, "failures", 0)

    async def timed(mode, q):
        """Run one question in one mode; return the result and the number of search failures."""
        before = n_failures()
        try:
            if mode == "sequential":
                r = await run_sequential(agent, q, max_hops=args.max_hops)
            else:
                r = await run_spechop(agent, q, max_hops=args.max_hops, max_threads=args.max_threads,
                                      verifier=args.verifier)
        finally:
            if hasattr(agent.search, "drain"):  # leftover threads of cancelled searches must not slow the next run
                await agent.search.drain()
        return r, n_failures() - before

    try:
        print("warm-up (not timed) ...")
        for mode in ("sequential", "spechop"):
            try:
                await timed(mode, WARMUP_QUESTION)
            except Exception as e:
                print(f"warm-up {mode} failed: {type(e).__name__}: {e}")
        with out.open("w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                q = row["question"]
                order = ("sequential", "spechop") if i % 2 == 0 else ("spechop", "sequential")
                try:
                    res = {mode: await timed(mode, q) for mode in order}
                except Exception as e:  # e.g. API error after retries; counted, never silently dropped
                    print(f"[{i + 1}/{len(rows)}] FAILED: {type(e).__name__}: {e}")
                    records.append({"id": row.get("id"), "question": q, "error": f"{type(e).__name__}: {e}"})
                    f.write(json.dumps(records[-1]) + "\n")
                    continue
                (s, s_fail), (h, h_fail) = res["sequential"], res["spechop"]
                rec = {"id": row.get("id"), "verifier": args.verifier, "source": row.get("source"), "question": q, "answers": row.get("answers"),
                       "first": order[0], "same_path": same_path(s, h),
                       "search_failures": {"sequential": s_fail, "spechop": h_fail},
                       "sequential": s.to_dict(), "spechop": h.to_dict()}
                records.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{i + 1}/{len(rows)}] seq {s.wall_time_s:5.1f}s  spechop {h.wall_time_s:5.1f}s  "
                      f"hops {len(s.hops)}/{len(h.hops)}  accepted {h.accepted}/{h.verified}")
    finally:
        await close_agent(agent)

    summarize(records, out)


if __name__ == "__main__":
    asyncio.run(main())
