#!/usr/bin/env bash
# Start the two local model servers used by `--preset local`:
#   generator  CoRAG-Llama3.1-8B-MultihopQA   on GPU 0, port 8000
#   speculator Llama-3.1-8B-Instruct          on GPU 1, port 8001
# Llama-3.1-8B-Instruct is gated on Hugging Face: accept its license and run `huggingface-cli login` first.
# Needs 2 GPUs with >= 24 GB each (one GPU works too: set GPU_SPEC=0 and MEM=0.45).
# Override any of the variables below, e.g.  SPEC_MODEL=Qwen/Qwen2.5-7B-Instruct bash scripts/serve_vllm.sh
set -euo pipefail

GEN_MODEL=${GEN_MODEL:-corag/CoRAG-Llama3.1-8B-MultihopQA}
SPEC_MODEL=${SPEC_MODEL:-meta-llama/Llama-3.1-8B-Instruct}
GPU_GEN=${GPU_GEN:-0}
GPU_SPEC=${GPU_SPEC:-1}
MEM=${MEM:-0.85}
LOG_DIR=${LOG_DIR:-logs}
mkdir -p "$LOG_DIR"
# Batch-invariant kernels: a request's output does not depend on which other requests share its batch.
# SpecHop runs several requests at once, so without this the same prompt can give different text in
# sequential and SpecHop runs. Costs some speed; set VLLM_BATCH_INVARIANT=0 for faster serving.
export VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-1}

CUDA_VISIBLE_DEVICES=$GPU_GEN nohup vllm serve "$GEN_MODEL" --port 8000 \
  --gpu-memory-utilization "$MEM" --max-model-len 8192 > "$LOG_DIR/generator.log" 2>&1 &
PID_8000=$!
CUDA_VISIBLE_DEVICES=$GPU_SPEC nohup vllm serve "$SPEC_MODEL" --port 8001 \
  --gpu-memory-utilization "$MEM" --max-model-len 4096 > "$LOG_DIR/speculator.log" 2>&1 &
PID_8001=$!

for port in 8000 8001; do
  pid_var=PID_$port
  echo -n "waiting for port $port "
  until curl -sf "http://localhost:$port/v1/models" > /dev/null; do
    if ! kill -0 "${!pid_var}" 2> /dev/null; then  # the server died (out of memory, no access to the model, ...)
      echo " failed; see $LOG_DIR/$([ $port = 8000 ] && echo generator || echo speculator).log"
      exit 1
    fi
    sleep 5; echo -n .
  done
  echo " ready"
done
