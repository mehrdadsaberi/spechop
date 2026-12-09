"""Offline tests of the SpecHop scheduler with a scripted agent and fixed call latencies."""
import asyncio

import pytest

from spechop import run_sequential, run_spechop, verify
from spechop.search import HOP_INDEX, PriorityLimiter, WebSearch

G, T, S, F = 0.10, 0.40, 0.02, 0.05   # generator, tool, speculator, final-answer latency (s)
def tol(n_sleeps):
    """Timer slack: each asyncio.sleep can overshoot by up to ~16 ms on Windows."""
    return 0.02 + 0.02 * n_sleeps
ANSWERS = ["paris", "berlin", "tokyo", "madrid", "lima", "oslo", "cairo", "quito"]


class FakeAgent:
    """Hop i asks "q{i} after <previous answer>": a wrong guess would leak into later sub-questions."""

    def __init__(self, n_hops, hits=(), fail_tool_at=None, spec_latency=S, guess_format=str,
                 miss_guess="nowhere", fail_gen_if=None, limiter=None):
        self.n_hops, self.hits, self.fail_tool_at = n_hops, set(hits), fail_tool_at
        self.spec_latency, self.guess_format, self.miss_guess = spec_latency, guess_format, miss_guess
        self.fail_gen_if = fail_gen_if  # predicate on the previous answer -> generator raises
        self.limiter = limiter  # if set: the tool makes two requests that share this limiter

    @staticmethod
    def _idx(sq):
        return int(sq.split()[0][1:])

    async def next_subquery(self, question, history):
        await asyncio.sleep(G)
        if len(history) >= self.n_hops:
            return None
        last = history[-1][1] if history else "start"
        if self.fail_gen_if is not None and self.fail_gen_if(last):
            raise RuntimeError("generator failed")
        return f"q{len(history) + 1} after {last}"

    async def observe(self, sq):
        if self.limiter is None:
            await asyncio.sleep(T)
        else:
            for _ in range(2):
                async with self.limiter():
                    await asyncio.sleep(T / 2)
        if self._idx(sq) == self.fail_tool_at:
            raise RuntimeError("tool failed")
        return ANSWERS[self._idx(sq)]

    async def speculate(self, sq):
        await asyncio.sleep(self.spec_latency)
        i = self._idx(sq)
        return self.guess_format(ANSWERS[i]) if i in self.hits else self.miss_guess

    async def final_answer(self, question, history):
        await asyncio.sleep(F)
        return history[-1][1] if history else ""


def expected_trajectory(n):
    sqs, last = [], "start"
    for i in range(1, n + 1):
        sqs.append(f"q{i} after {last}")
        last = ANSWERS[i]
    return sqs


def run(coro):
    return asyncio.run(coro)


def test_sequential_baseline():
    r = run(run_sequential(FakeAgent(4), "q"))
    assert [h.subquery for h in r.hops] == expected_trajectory(4)
    assert r.wall_time_s == pytest.approx(4 * (G + T) + G + F, abs=tol(10))


@pytest.mark.parametrize("n", [1, 3, 5])
def test_all_hits_matches_sequential_and_is_faster(n):
    agent = FakeAgent(n, hits=range(1, n + 1))
    seq, spec = run(run_sequential(agent, "q")), run(run_spechop(agent, "q"))
    assert [h.subquery for h in spec.hops] == [h.subquery for h in seq.hops] == expected_trajectory(n)
    assert spec.answer == seq.answer
    assert all(h.accepted for h in spec.hops)
    # chain: G and S back to back; finish when the last tool call returns, then the final answer
    expected = max((n + 1) * G + n * S, n * G + (n - 1) * S + T) + F
    assert spec.wall_time_s == pytest.approx(expected, abs=tol(2 * n + 2))
    assert spec.wall_time_s < seq.wall_time_s - (n - 1) * 0.3


@pytest.mark.parametrize("n", [1, 4])
def test_all_misses_same_as_sequential(n):
    agent = FakeAgent(n, hits=())
    seq, spec = run(run_sequential(agent, "q")), run(run_spechop(agent, "q"))
    assert [h.subquery for h in spec.hops] == expected_trajectory(n)
    assert [h.answer for h in spec.hops] == ANSWERS[1:n + 1]
    assert spec.wall_time_s == pytest.approx(seq.wall_time_s, abs=tol(2 * n + 2))


@pytest.mark.parametrize("miss", [1, 2, 3, 4, 5])
def test_rollback_on_a_miss_at_any_position(miss):
    n = 5
    agent = FakeAgent(n, hits=set(range(1, n + 1)) - {miss})
    spec = run(run_spechop(agent, "q"))
    assert [h.subquery for h in spec.hops] == expected_trajectory(n)   # no wrong guess leaked
    assert [h.answer for h in spec.hops] == ANSWERS[1:n + 1]
    assert [h.accepted for h in spec.hops] == [i != miss for i in range(1, n + 1)]
    if miss < n:
        assert spec.cancelled  # downstream work after the miss was cancelled
    seq = run(run_sequential(agent, "q"))
    assert spec.wall_time_s < seq.wall_time_s


def test_max_hops_cap():
    agent = FakeAgent(10, hits=range(1, 11))
    spec = run(run_spechop(agent, "q", max_hops=3))
    seq = run(run_sequential(agent, "q", max_hops=3))
    assert [h.subquery for h in spec.hops] == [h.subquery for h in seq.hops] == expected_trajectory(3)
    assert spec.hops[-1].accepted is None  # last allowed hop is not speculated
    assert spec.calls.get("speculate", 0) == 2


@pytest.mark.parametrize("k", [1, 2])
def test_max_threads_bounds_parallel_tool_calls(k):
    agent = FakeAgent(5, hits=range(1, 6))
    spec = run(run_spechop(agent, "q", max_threads=k))
    assert spec.peak_parallel_tool_calls <= k
    assert [h.subquery for h in spec.hops] == expected_trajectory(5)
    if k == 1:  # one thread at a time is sequential execution
        seq = run(run_sequential(agent, "q"))
        assert spec.wall_time_s == pytest.approx(seq.wall_time_s, abs=tol(12))


def test_unbounded_runs_tool_calls_in_parallel():
    spec = run(run_spechop(FakeAgent(5, hits=range(1, 6)), "q"))
    assert spec.peak_parallel_tool_calls >= 3


def test_tool_error_propagates_and_leaves_no_tasks():
    async def go():
        with pytest.raises(RuntimeError, match="tool failed"):
            await run_spechop(FakeAgent(5, hits=range(1, 6), fail_tool_at=2), "q")
        await asyncio.sleep(0)
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert run(go()) == []


def test_no_tasks_left_after_success():
    async def go():
        await run_spechop(FakeAgent(5, hits={1, 3}), "q")
        await asyncio.sleep(0)
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert run(go()) == []


def test_accepted_guess_with_different_formatting_commits_the_tool_answer():
    agent = FakeAgent(4, hits=range(1, 5), guess_format=lambda a: f"The {a.title()}.")
    seq, spec = run(run_sequential(agent, "q")), run(run_spechop(agent, "q"))
    assert all(h.accepted for h in spec.hops)
    assert [h.answer for h in spec.hops] == ANSWERS[1:5]        # tool text, not the guess
    assert spec.answer == seq.answer == ANSWERS[4]              # final answer sees tool text only
    assert spec.wall_time_s < seq.wall_time_s - 0.5


def test_tool_faster_than_speculator_degrades_to_sequential():
    agent = FakeAgent(3, hits=range(1, 4), spec_latency=T + 0.2)
    seq, spec = run(run_sequential(agent, "q")), run(run_spechop(agent, "q"))
    assert [h.subquery for h in spec.hops] == expected_trajectory(3)
    assert all(h.accepted is None for h in spec.hops)          # guess dropped, hop not speculated
    assert spec.cancelled.get("speculate") == 3
    assert spec.wall_time_s == pytest.approx(seq.wall_time_s, abs=tol(10))


def test_unusable_guess_is_not_built_on():
    agent = FakeAgent(4, miss_guess="I don't know")
    seq, spec = run(run_sequential(agent, "q")), run(run_spechop(agent, "q"))
    assert [h.subquery for h in spec.hops] == expected_trajectory(4)
    assert spec.calls["subquery"] == seq.calls["subquery"]     # no generation from a non-answer
    assert "subquery" not in spec.cancelled
    assert spec.wall_time_s == pytest.approx(seq.wall_time_s, abs=tol(12))


def test_generator_error_on_speculative_chain_is_absorbed():
    # The generator fails whenever it is given a guess (guesses end in "."), never on tool answers.
    agent = FakeAgent(4, hits=range(1, 5), guess_format=lambda a: a + ".",
                      fail_gen_if=lambda last: last.endswith("."))
    seq, spec = run(run_sequential(agent, "q")), run(run_spechop(agent, "q"))
    assert [h.subquery for h in spec.hops] == expected_trajectory(4)
    assert spec.answer == seq.answer
    assert spec.wall_time_s == pytest.approx(seq.wall_time_s, abs=tol(12))


def test_generator_error_on_verified_state_propagates():
    with pytest.raises(RuntimeError, match="generator failed"):
        run(run_spechop(FakeAgent(4, hits=range(1, 5), fail_gen_if=lambda last: last == "berlin"), "q"))


def test_priority_limiter_serves_earlier_hops_first():
    async def go():
        lim, order = PriorityLimiter(1), []

        async def req(hop, name):
            HOP_INDEX.set(hop)
            async with lim():
                order.append(name)
                await asyncio.sleep(0.01)

        first = asyncio.create_task(req(0, "first"))
        await asyncio.sleep(0)
        tasks = [asyncio.create_task(req(h, f"hop{h}")) for h in (3, 2, 1)]
        await asyncio.sleep(0)
        tasks[1].cancel()  # a cancelled waiter is skipped
        await asyncio.gather(first, *tasks, return_exceptions=True)
        async with lim():  # the slot is free again
            pass
        return order
    assert run(go()) == ["first", "hop1", "hop3"]


def test_shared_tool_limit_does_not_slow_the_verified_hop():
    # One request at a time to the tool; speculative calls for later hops must not delay the front hop.
    n = 4
    seq = run(run_sequential(FakeAgent(n, limiter=PriorityLimiter(1)), "q"))
    miss = run(run_spechop(FakeAgent(n, limiter=PriorityLimiter(1)), "q"))
    hit = run(run_spechop(FakeAgent(n, hits=range(1, n + 1), limiter=PriorityLimiter(1)), "q"))
    # Requests already running are not interrupted, so the front hop can wait for at most one
    # speculative request (T/2 here) per hop; it never queues behind the whole speculative chain.
    assert miss.wall_time_s <= seq.wall_time_s + n * T / 2 + tol(4 * n + 2)
    assert hit.wall_time_s < seq.wall_time_s


@pytest.mark.parametrize("spec,target,ok", [
    ("Paris", "Paris", True),
    ("Ning Hao", "Ning Hao.", True),
    ("The Beatles", "beatles", True),
    ("Café de Flore", "Cafe de Flore", True),
    ("1 January 1885", "January 1, 1885", True),
    ("Smith, John", "John Smith", True),
    ("paris, France", "Paris", False),                        # adds a fact the tool did not return
    ("China", "Taiyuan, China", False),                       # drops a fact the tool returned
    ("Frederick William III of Prussia", "Frederick William III", False),
    ("1884", "1885", False),
    ("Berlin", "Paris", False),
    ("not married", "married", False),
    ("I don't know", "I don't know", False),                  # a refusal is never a usable guess
    ("Paris", "No relevant information found", False),
    ("No relevant information found", "No relevant information found", False),
    ("", "", False),
])
def test_verifier(spec, target, ok):
    assert verify(spec, target, method="exact") is ok


@pytest.mark.parametrize("spec,target,sq,ok", [
    ("Paris", "Paris", "capital of France?", True),
    ("Ning Hao", "Ning Hao.", "Who directed Breakup Buddies?", True),
    ("Paris, France", "Paris", "capital of France?", True),                  # containment
    ("Jilin, China", "China", "Where is Ning Hao from?", True),               # looser than exact
    ("Frederick William III of Prussia", "Frederick William III", "father?", True),
    ("Paris and Lyon and Nice", "Paris", "cities?", False),                  # one answer turned into a list
    ("1884", "1885", "birth year?", False),
    ("Berlin", "Paris", "capital of France?", False),
    ("No", "No relevant information found", "Is it in Europe?", False),     # the tool found nothing
    ("I don't know", "Paris", "capital of France?", False),
    ("No relevant information found", "Paris", "capital of France?", False),
])
def test_overlap_verifier(spec, target, sq, ok):
    assert verify(spec, target, sq, method="overlap") is ok


def test_spechop_with_overlap_verifier():
    agent = FakeAgent(4, hits=range(1, 5), guess_format=lambda a: f"{a}, Earth")
    exact = run(run_spechop(agent, "q", verifier="exact"))
    overlap = run(run_spechop(agent, "q", verifier="overlap"))
    assert not any(h.accepted for h in exact.hops)      # extra words: rejected by the exact verifier
    assert all(h.accepted for h in overlap.hops)        # contains the tool's answer: accepted by overlap
    assert [h.answer for h in overlap.hops] == ANSWERS[1:5]  # committed hops still hold the tool's answer
    with pytest.raises(ValueError):
        run(run_spechop(agent, "q", verifier="fuzzy"))


# ── web search engine fallback (fake engines, no network) ───────────────────

def fake_engines(spec):
    """A stand-in for ddgs.DDGS: spec maps engine -> (delay_s, hits or an exception), and calls are logged."""
    import time
    calls = []

    class FakeDDGS:
        def text(self, query, max_results, backend):
            calls.append(backend)
            delay, out = spec[backend]
            time.sleep(delay)
            if isinstance(out, Exception):
                raise out
            return [{"title": f"{backend} {i}", "body": f"{backend} snippet", "href": ""} for i in range(out)]
    return FakeDDGS, calls


def web_search(spec, **kw):
    ws = WebSearch(engines=",".join(spec), retries=0, **kw)
    ws._ddgs_cls, calls = fake_engines(spec)
    return ws, calls


async def timed_search(ws, query="q"):
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    docs = await ws.search(query)
    took = loop.time() - t0
    await ws.close()
    return docs, took


def test_web_search_skips_an_engine_that_stalls_past_the_time_limit():
    ws, calls = web_search({"bing": (1.5, 3), "yahoo": (0.05, 2)}, engine_timeout_s=0.2)
    docs, took = run(timed_search(ws))
    assert [d.title for d in docs] == ["yahoo 0", "yahoo 1"] and took < 1.0
    assert calls == ["bing", "yahoo"]


def test_web_search_uses_only_the_first_engine_when_it_answers():
    ws, calls = web_search({"bing": (0.05, 2), "yahoo": (0.05, 2)}, engine_timeout_s=1.0)
    docs, _ = run(timed_search(ws))
    assert docs[0].title == "bing 0" and calls == ["bing"]


def test_web_search_moves_on_at_once_after_a_failure():
    ws, calls = web_search({"bing": (0.0, RuntimeError("rate limited")), "yahoo": (0.05, 1)}, engine_timeout_s=5.0)
    docs, took = run(timed_search(ws))
    assert docs[0].title == "yahoo 0" and took < 1.0


def test_web_search_counts_a_failure_when_every_engine_fails():
    ws, _ = web_search({"bing": (0.0, RuntimeError("x")), "yahoo": (0.0, 0)}, engine_timeout_s=1.0)
    docs, _ = run(timed_search(ws))
    assert docs == [] and ws.failures == 1
