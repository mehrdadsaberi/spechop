"""Sequential execution and SpecHop execution of the same agent.

Sequential:  G -> T -> G -> T -> ... -> final answer        (every hop waits for the slow tool T)

SpecHop:     G launches T (the real tool call) and S (a fast speculator) on the same sub-question.
             As soon as S returns, G continues from S's guess and launches the next T and S, so
             several tool calls run at once. When the oldest T returns, the verifier compares it
             with the guess the chain continued from:
               accept -> commit the hop; everything built on it stays valid
               reject -> commit the hop, cancel all downstream work, and continue from the
                         verified state
             Every committed hop stores the tool's own answer, and the final answer is written
             from tool answers only. Later sub-questions are written from the accepted guess; with
             verifier="exact" the guess has the same words as the tool's answer, so the chain is
             the one the agent would have built from the tool's answer, while "overlap" (default)
             also accepts guesses that say a bit more or less than the tool.
             If T returns before S, the guess is dropped and the hop is committed unspeculated.

`max_threads` bounds how many unverified hops (each with its tool call) the speculation window may hold
(None = unbounded, `k = inf` in the paper).
Tool calls run concurrently; a tool that limits its own concurrency should use `search.PriorityLimiter`,
so that speculative calls for later hops never delay the hop the chain is waiting on.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Optional

from .agent import Agent
from .search import HOP_INDEX
from .verifier import VERIFIERS, is_usable_guess, verify

log = logging.getLogger(__name__)


@dataclass
class Hop:
    """One committed step of the trajectory."""
    subquery: str
    answer: str                         # the tool's answer (what the agent continues from)
    spec_answer: Optional[str] = None   # speculator's guess (None if this hop was not speculated)
    accepted: Optional[bool] = None     # verifier decision (None if not speculated)


@dataclass
class Result:
    """Outcome of one run: the answer, the trajectory, real wall-clock time and call statistics."""
    mode: str                                            # "sequential" or "spechop"
    question: str
    answer: str
    hops: list[Hop]
    wall_time_s: float                                   # real elapsed time, start to final answer
    calls: dict = field(default_factory=dict)            # completed calls per kind
    cancelled: dict = field(default_factory=dict)        # calls cancelled (e.g. after a rejected guess)
    call_time_s: dict = field(default_factory=dict)      # total seconds of completed calls per kind
    peak_parallel_tool_calls: int = 0
    timeline: list = field(default_factory=list)         # [kind, start_s, end_s, "done"/"cancelled"] per call

    @property
    def accepted(self) -> int:
        """Number of hops whose guess the verifier accepted."""
        return sum(h.accepted is True for h in self.hops)

    @property
    def verified(self) -> int:
        """Number of hops whose guess was checked by the verifier."""
        return sum(h.accepted is not None for h in self.hops)

    def to_dict(self) -> dict:
        """JSON-serializable form (used for the benchmark output)."""
        return asdict(self)


class _Recorder:
    """Counts and times every agent call; tracks how many tool calls run in parallel."""

    def __init__(self):
        """Start with all counters at zero."""
        self.calls, self.cancelled, self.time_s = Counter(), Counter(), Counter()
        self.in_flight = Counter()
        self.peak_tool = 0
        self.t0 = time.perf_counter()  # start of the run; timeline times are relative to it
        self.timeline: list = []

    async def run(self, kind: str, coro):
        """Await `coro` as one call of type `kind`, recording its duration or its cancellation."""
        t0 = time.perf_counter()
        self.in_flight[kind] += 1
        if kind == "observe":
            self.peak_tool = max(self.peak_tool, self.in_flight[kind])
        try:
            out = await coro
        except asyncio.CancelledError:
            self.cancelled[kind] += 1
            self._log(kind, t0, "cancelled")
            raise
        finally:
            self.in_flight[kind] -= 1
        self.calls[kind] += 1
        self.time_s[kind] += time.perf_counter() - t0
        self._log(kind, t0, "done")
        return out

    def _log(self, kind: str, start: float, status: str) -> None:
        """Add one call to the timeline."""
        self.timeline.append([kind, round(start - self.t0, 3), round(time.perf_counter() - self.t0, 3), status])

    def result(self, mode, question, answer, hops, wall) -> Result:
        """Package a finished run together with the recorded call statistics."""
        return Result(mode, question, answer, hops, wall, dict(self.calls), dict(self.cancelled),
                      {k: round(v, 4) for k, v in self.time_s.items()}, self.peak_tool,
                      sorted(self.timeline, key=lambda e: e[1]))


async def run_sequential(agent: Agent, question: str, *, max_hops: int = 6) -> Result:
    """Answer `question` the normal way: each hop waits for its tool call before the next one."""
    rec, t0 = _Recorder(), time.perf_counter()
    hops: list[Hop] = []
    while len(hops) < max_hops:
        history = [(h.subquery, h.answer) for h in hops]
        sq = await rec.run("subquery", agent.next_subquery(question, history))
        if sq is None:
            break
        hops.append(Hop(sq, await rec.run("observe", agent.observe(sq))))
    answer = await rec.run("final", agent.final_answer(question, [(h.subquery, h.answer) for h in hops]))
    return rec.result("sequential", question, answer, hops, time.perf_counter() - t0)


@dataclass
class _Thread:
    """One in-flight hop: its sub-question, real tool call, and speculative guess."""
    subquery: str
    target: asyncio.Task
    spec: Optional[asyncio.Task]  # None for the last allowed hop (nothing to continue to)


async def run_spechop(agent: Agent, question: str, *, max_hops: int = 6,
                      max_threads: Optional[int] = None, verifier: str = "overlap") -> Result:
    """Answer `question` with SpecHop. `verifier` is "overlap" (default, as in the paper) or "exact" (see verifier.py)."""
    if max_threads is not None and max_threads < 1:
        raise ValueError("max_threads must be >= 1 or None")
    if verifier not in VERIFIERS:
        raise ValueError(f"unknown verifier {verifier!r}; choose from {sorted(VERIFIERS)}")
    rec, t0 = _Recorder(), time.perf_counter()
    committed: list[Hop] = []    # verified hops
    window: list[_Thread] = []   # speculative chain, oldest first; window[0] is verified next
    gen: Optional[asyncio.Task] = None  # in-flight sub-question generation for the chain's next hop
    chain_done = False           # the generator said "done" at the end of the current chain
    chain_stalled = False        # generation on a speculative chain failed: wait for verification
    tasks: list[asyncio.Task] = []

    def spawn(coro) -> asyncio.Task:
        """Start a task and remember it, so nothing is left running when this function returns."""
        task = asyncio.create_task(coro)
        tasks.append(task)
        return task

    async def observe(sq: str, hop: int) -> str:
        """The real tool call for hop number `hop`."""
        HOP_INDEX.set(hop)  # tools with a PriorityLimiter serve earlier hops first
        return await rec.run("observe", agent.observe(sq))

    async def guess(sq: str) -> str:
        """The speculator's guess; a failure counts as an unusable guess instead of an error."""
        try:
            return await rec.run("speculate", agent.speculate(sq))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a failed speculation is just a rejected one
            log.warning("speculator failed on %r: %s", sq, e)
            return ""

    def chain_history():
        """The history the next sub-question is generated from."""
        # Verified tool answers, then the speculator's guesses for the hops still in flight.
        return ([(h.subquery, h.answer) for h in committed]
                + [(t.subquery, t.spec.result()) for t in window])

    def drop_chain():
        """Cancel all speculative work after a rejected guess; continue from the verified state."""
        nonlocal gen, chain_done, chain_stalled
        for t in window:
            t.target.cancel()
            if t.spec is not None:
                t.spec.cancel()
        window.clear()
        if gen is not None:
            gen.cancel()
            gen = None
        chain_done = chain_stalled = False

    def can_extend() -> bool:
        """Whether a new sub-question can be generated now."""
        if chain_done or chain_stalled or gen is not None:
            return False
        if len(committed) + len(window) >= max_hops:
            return False
        if max_threads is not None and len(window) >= max_threads:
            return False
        if not window:
            return True
        # the next sub-question builds on the newest guess, so it must exist and be usable
        last = window[-1].spec
        return last is not None and last.done() and is_usable_guess(last.result())

    try:
        while True:
            # 1) Verify finished tool calls, oldest first.
            while window and window[0].target.done():
                th = window.pop(0)
                target_answer = th.target.result()  # a tool failure propagates
                if th.spec is None or not th.spec.done():
                    # Nothing was built on this hop yet (last allowed hop, or the tool beat the
                    # speculator; the chain cannot have grown past a guess that is not ready).
                    if th.spec is not None:
                        th.spec.cancel()
                    committed.append(Hop(th.subquery, target_answer))
                    continue
                spec_answer = th.spec.result()
                accepted = verify(spec_answer, target_answer, th.subquery, verifier)
                committed.append(Hop(th.subquery, target_answer, spec_answer, accepted))
                if not accepted:
                    drop_chain()
            if chain_stalled and not window:
                chain_stalled = False  # everything is verified now: regenerate from there

            # 2) A new sub-question is ready: launch its tool call and speculation.
            if gen is not None and gen.done():
                task, gen = gen, None
                try:
                    sq = task.result()
                except Exception as e:
                    if not window:
                        raise  # generation from the verified state failed (as it would sequentially)
                    log.warning("sub-question generation failed on a speculative chain: %s", e)
                    chain_stalled = True
                    continue
                if sq is None:
                    chain_done = True
                else:
                    hop = len(committed) + len(window)
                    window.append(_Thread(sq, spawn(observe(sq, hop)),
                                          None if hop + 1 >= max_hops else spawn(guess(sq))))
                continue

            # 3) Extend the chain (from the verified state if the window is empty).
            if can_extend():
                gen = spawn(rec.run("subquery", agent.next_subquery(question, chain_history())))

            if not window and gen is None:
                break  # agent is done, or max_hops reached

            # 4) Sleep until the oldest tool call, the newest guess, or the generator finishes.
            waits = [gen] if gen is not None else []
            if window:
                waits.append(window[0].target)
                if window[-1].spec is not None and not window[-1].spec.done():
                    waits.append(window[-1].spec)
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)

        history = [(h.subquery, h.answer) for h in committed]
        answer = await rec.run("final", agent.final_answer(question, history))
        wall = time.perf_counter() - t0
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return rec.result("spechop", question, answer, committed, wall)
