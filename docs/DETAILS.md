# SpecHop: details

Back to the [README](../README.md).

- [How SpecHop runs](#how-spechop-runs)
- [Benchmark](#benchmark)
- [Options](#options)
- [Use your own models or tool](#use-your-own-models-or-tool)
- [The verifiers](#the-verifiers)
- [When does SpecHop help?](#when-does-spechop-help)
- [Determinism and fair timing](#determinism-and-fair-timing)
- [Code map](#code-map)

## How SpecHop runs

Each hop of the agent has four calls:

1. **generator M** writes the next sub-question (or says it is done);
2. **tool T** answers it: web search, then a reader model turns the pages into a short answer;
3. **speculator S** guesses T's answer without any search;
4. at the end, M writes the final answer from the sub-question answers.

Sequential execution waits for T at every hop. SpecHop starts S next to every T call and lets M write
the next sub-question from S's guess right away, so the tool calls of several hops run at the same
time. The scheduler (`spechop/spechop.py`) is event-driven: the moment the oldest open tool call
returns, the verifier compares it with the guess that the chain was built on.

- **Match:** the hop is committed with the tool's answer, and everything built on it is kept.
- **Mismatch:** the hop is committed with the tool's answer, every later call is cancelled, and the
  chain continues from the tool's answer.

Committed hops and the final answer always use the tool's own answer, never a guess. Sub-questions
written after an accepted guess are kept, so with the `overlap` verifier they may be worded from the
guess rather than from the tool's answer; with `exact` they are the ones the tool's answer would give.

## Benchmark

```bash
python benchmark.py --n 50
python benchmark.py --questions my.jsonl      # one {"question": "...", "answers": ["..."]} per line
```

Each question runs both ways, one question at a time, alternating which mode goes first, after one
untimed warm-up question. No question is filtered out and failures are counted. It prints:

- mean and median wall-clock time per question in each mode;
- relative latency as a mean (total SpecHop time / total sequential time, with a bootstrap 95% CI) and
  as a median over questions (SpecHop time / sequential time); the median is less sensitive to the
  few questions where a free search engine stalls for 20-30 s in one of the two runs;
- how many questions asked the same sub-questions in both runs and the relative latency on those
  (search results and hosted LLMs change from call to call, so the two runs can take different paths);
- relative latency by dataset and by which mode ran first (the second run may profit from warm
  connections);
- the acceptance rate, hops, completed and cancelled calls per question, the share of hops where the
  tool found nothing, search failures, and EM/F1 if gold answers are given.

Every trajectory, with a timeline of every call, is written to `outputs/`;
`python benchmark.py --summarize <file>.jsonl` reprints the summary of a saved run. Our run of
`python benchmark.py --preset local --speculator-model gpt-4o --n 50` is in [`results/`](../results/summary.txt).

`data/questions.jsonl` holds 200 questions: 100 drawn at random from the 2WikiMultihopQA dev set
(Apache-2.0) and 100 from the MuSiQue-Ans dev set (CC BY 4.0), seed 0; `data/make_questions.py`
rebuilds it. Both datasets have some label noise, so treat EM/F1 as a sanity check (the agent is the
same in both modes, so the two should be close).

## Options

`run.py` and `benchmark.py` share these options:

| Option | Meaning |
|---|---|
| `--preset openai\|local` | model setup (see the README) |
| `--generator-model`, `--speculator-model` | override a role's model (a new model starts from OpenAI defaults) |
| `--generator-url`, `--speculator-url` | any OpenAI-compatible endpoint, e.g. a vLLM server |
| `--*-reasoning-effort` | for reasoning models, e.g. `none`, `minimal`, `low` |
| `--profile chat\|corag` | prompt format; `corag` uses the prompts CoRAG was fine-tuned on |
| `--search web\|wikipedia` | the tool (both free, no key) |
| `--verifier overlap\|exact` | see [the verifiers](#the-verifiers) |
| `--max-hops` | trajectory cap (default 6) |
| `--max-threads` | cap on unverified hops (tool calls) ahead of the verified chain (default: unbounded) |

If your OpenAI project requires a regional endpoint, set `OPENAI_BASE_URL`
(e.g. `https://us.api.openai.com/v1`).

**Stop rule.** With `--profile chat` the generator replies `DONE` when it can answer. With
`--profile corag` (CoRAG's prompts have no "done" instruction) and in both profiles, a sub-question
that repeats an earlier one ends the trajectory. The rule is identical in both modes.

**Search tools.**

- `web` (default): free web search through the [`ddgs`](https://pypi.org/project/ddgs/) metasearch
  package. Engines are tried one at a time in a fixed order (Bing, Yahoo, Google), and the next one is
  used only if a search fails, finds nothing or takes more than 8 s, so the same query gives stable
  results. The result pages are downloaded
  concurrently; each document is the search snippet plus the page paragraphs that share the most
  words with the sub-question (a page that does not download in time leaves just the snippet).
- `wikipedia`: the public MediaWiki API, the lead paragraph plus the most related paragraphs of the
  top 3 articles. Wikimedia rate-limits bursts, so it can stall under heavy use.

## Use your own models or tool

Any OpenAI-compatible endpoint works for either role:

```bash
python run.py --generator-model gpt-5.4-mini --speculator-model gpt-4o-mini "..."
python run.py --generator-url http://localhost:8000/v1 --generator-model Qwen/Qwen3-8B \
              --speculator-url http://localhost:8001/v1 --speculator-model Qwen/Qwen3-1.7B "..."
```

From Python, plug in any tool: an object with `async def search(query) -> list[Document]`.
If the tool limits how many requests run at once, use `spechop.PriorityLimiter` instead of a
semaphore: it serves earlier hops first, so speculative calls for later hops never hold up the hop
being verified.

```python
import asyncio
from spechop import Agent, LLM, LLMConfig, Document, run_sequential, run_spechop

class MyTool:
    async def search(self, query):
        return [Document(title="...", text="...")]
    async def close(self): ...

agent = Agent(generator=LLM(LLMConfig("gpt-6-luna", reasoning_effort="none")),
              speculator=LLM(LLMConfig("gpt-4o")),
              search=MyTool())
result = asyncio.run(run_spechop(agent, "Who was the father of the founder of ...?"))
print(result.answer, result.wall_time_s, [(h.subquery, h.answer, h.accepted) for h in result.hops])
```

## The verifiers

`spechop/verifier.py` has two deterministic verifiers (string checks, no model call); choose with
`--verifier` or `run_spechop(..., verifier=...)`.

- `overlap` (default): token-overlap matching, the verifier used in the paper. It accepts containment
  ("Paris, France" vs "Paris"), or, if the numbers in the tool's answer appear in the guess, a guess
  covering at least 72% of the tool answer's content words (words copied from the sub-question are
  ignored) or with word-set Jaccard overlap of at least 0.55. Unlike the paper's version it never
  accepts anything when the tool found no answer.
- `exact`: a guess is accepted only if it has the same words as the tool's answer, ignoring case,
  punctuation, accents, articles and word order ("1 January 1885" = "January 1, 1885"). Anything more
  or less is rejected ("China" vs "Taiyuan, China", "1884" vs "1885"). Stricter, so it accepts fewer
  guesses and gives less speedup, but when a guess is accepted the sub-questions written from it are
  the ones the tool's answer would have produced.

With either verifier, refusals and "No relevant information found" are never accepted and never
built on.

## When does SpecHop help?

The speedup grows with how slow the tool is relative to the generator, and with how often the
speculator guesses right. If every guess is rejected, SpecHop takes about as long as sequential
execution and spends extra speculator calls and cancelled tool and generator calls (`benchmark.py`
reports both). If the tool answers before the speculator, the guess is dropped and the hop runs as in
sequential execution. An accepted guess on the last hop saves nothing.

The free search engines behind `--search web` rate-limit bursts of concurrent requests, and SpecHop
sends several searches at once, so some of its tool calls stall for 10-30 s. With a tool that handles
concurrent calls reliably (a paid search API, a local retriever), expect a larger speedup.

## Determinism and fair timing

The two modes are timed on the same questions with the same models and settings; nothing from one
run is reused in the other. Requests use temperature 0 and a fixed seed (except reasoning efforts
other than `none`, where reasoning models do not accept a temperature). Some variation remains and is
reported, not hidden:

- web search results and page download times change from call to call;
- hosted APIs are not fully deterministic even at temperature 0;
- vLLM output can depend on which requests share a batch; `scripts/serve_vllm.sh` turns on vLLM's
  batch-invariant mode (`VLLM_BATCH_INVARIANT=1`) to remove this, at some cost in speed.

This is a clean reimplementation for use and comparison, not the code that produced the paper's
tables (those used other models, a local E5 retriever and simulated tool latency), so numbers differ.

## Code map

| File | What it does |
|---|---|
| `spechop/spechop.py` | `run_sequential` and `run_spechop` (the scheduler) |
| `spechop/agent.py` | prompts and the four agent calls: sub-question, tool + reader, speculation, final answer |
| `spechop/verifier.py` | the `overlap` and `exact` verifiers |
| `spechop/search.py` | web and Wikipedia search, `PriorityLimiter` |
| `spechop/llm.py` | async client for any OpenAI-compatible endpoint |
| `spechop/presets.py` | the presets and shared command-line options |
| `run.py` / `benchmark.py` | one question both ways / wall-clock speedup on a question set |
| `scripts/serve_vllm.sh` | starts the two local vLLM servers |
| `data/make_questions.py` | rebuilds the bundled question sample |
| `results/` | our benchmark run: every question's trajectories and call timeline, and its summary |
| `tests/test_spechop.py` | offline tests with a scripted agent and fixed latencies (`pytest`) |

The `corag` prompt profile reproduces the prompts of CoRAG (Wang et al., 2025, MIT License).
