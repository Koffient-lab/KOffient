#!/usr/bin/env bash
# Review finding M4: KV q8_0 quality was checked on the GPU only; the CPU flash-attention path (as on the phone) uses
# other kernels. Final Granite file on the CPU with KV q8_0, function calling and JSON, compared pairwise with the
# same file and tasks with f16 KV (stage 1 of the token-table check, empty label). Starts after stage 2.
set -u
W='C:\koffient-work'; PY=/c/koffient-work/venv/Scripts/python.exe; LOG=/c/koffient-work/results/logs
NLOG="$LOG/granite-kvq8-cpu.log"; WAIT_LOG="$LOG/granite-emb4-cpu2.log"
M='C:\koffient-work\models\granite-4.0-1b\6a7381b\granite-4.0-1b-q4_0-emb-q4_0-imat-ffn_down-q4_0.gguf'
export PYTHONIOENCODING=utf-8
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$NLOG"; }
until grep -q "all done" "$WAIT_LOG" 2>/dev/null; do sleep 60; done
say "start"
"$PY" -I -m koffient_tooling quality run --work-dir "$W" --model "$M" --tasks bfcl-en,bfcl-ru,jsonschema \
  --kv-cache-type q8_0 --label kv-q8_0 --servers 1 --threads 8 >> "$LOG/granite-kvq8-cpu-fast.log" 2>&1
say "done (exit $?)"
say "all done"
