# SpecHop: Continuous Speculation for Accelerating Multi-Hop Retrieval Agents

Official code for **SpecHop** (NeurIPS 2026).

**Mehrdad Saberi\*, Keivan Rezaei\*, Soheil Feizi** &nbsp;(\* equal contribution)

[Paper (arXiv)](https://arxiv.org/abs/2605.21965) · [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/loc/atlanta/poster/150381)

![SpecHop overview](assets/spechop.png)

A multi-hop agent alternates between writing a sub-question and waiting for a slow tool such as web
search. SpecHop runs a fast **speculator** next to every tool call and lets the agent continue from
its guess while the tool is still running, so the tool calls of several hops overlap. When a tool call
returns, a deterministic **verifier** checks the guess: on a match the work built on it is kept,
otherwise it is cancelled and the agent continues from the tool's answer. Committed hops and the final
answer always use the tool's own answer, never a guess.

**→ [Details: options, verifiers, benchmark, custom tools, code map](docs/DETAILS.md)**

## Install

```bash
pip install -e .            # Python >= 3.10
```

## Quickstart

```bash
export OPENAI_API_KEY=...
python run.py "Where was the director of the film Breakup Buddies born?"
```

This answers the question twice, sequentially and with SpecHop, over free web search, and prints both
trajectories and wall-clock times. Models: generator `gpt-6-luna`, speculator `gpt-4o`.

**Local models** (no API key): generator [CoRAG-Llama3.1-8B](https://huggingface.co/corag/CoRAG-Llama3.1-8B-MultihopQA),
speculator Llama-3.1-8B-Instruct, served with [vLLM](https://github.com/vllm-project/vllm) on 2 GPUs (24 GB+ each):

```bash
pip install vllm
bash scripts/serve_vllm.sh          # starts both servers (ports 8000/8001) and waits until ready
python run.py --preset local "Where was the director of the film Breakup Buddies born?"
```

## Measure the speedup

```bash
python benchmark.py --n 50          # add --preset local for the local models
```

Runs each question sequentially and with SpecHop on a bundled sample of 2WikiMultihopQA and MuSiQue
questions, and reports the relative latency (SpecHop time / sequential time), the speculator's
acceptance rate and answer accuracy.

With `python benchmark.py --preset local --speculator-model gpt-4o --n 50` (generator CoRAG-8B, speculator
gpt-4o, free web search) we measured a relative latency of **0.73 median** per question and **0.83 mean**
(total time), with the same answer accuracy in both modes; free search engines occasionally stall for
20-30 s, which weighs on the mean. Full per-question results: [results/](results/summary.txt).

## Citation

```bibtex
@inproceedings{saberi2026spechop,
  title     = {SpecHop: Continuous Speculation for Accelerating Multi-Hop Retrieval Agents},
  author    = {Saberi, Mehrdad and Rezaei, Keivan and Feizi, Soheil},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
