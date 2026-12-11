# Experiment scripts

Scripts of the experiments described in [`docs/models/METHODOLOGY.md`](../../docs/models/METHODOLOGY.md), kept as
they were run. They assume the work folder `C:\koffient-work` (see [`tooling/README.md`](../README.md)), adb at
`C:\Android\platform-tools`, Git Bash on Windows and one Android phone connected over USB with debugging on. Results
go to `C:\koffient-work\results\` (runs.jsonl, quality.jsonl, logs/, raw/).

## phone/

| Script | What it measures |
|---|---|
| `phone-check.sh` | The MVP files on the phone: checks the CPU (dotprod required), picks the big cores, 3 interleaved rounds of `bench run` (short prompt and six-tool request), then n_ctx 4096 for memory |
| `phone-opt.sh` + `opt_device.sh` | Thread scaling 1-4 on the big cores, micro-batch x flash attention, `--poll` / `--cpu-strict` / `--prio`, prompt cache through `llama-completion --prompt-cache`; then memory runs (KV q8_0, micro-batch 128, 4-bit token table) |
| `phone-cache2.sh` + `cache_probe.py` | Prompt cache with the model resident: `llama-server` on the phone, requests through the model's chat template, cold / warm / slot save-restore |
| `phone-threads.sh` | 4/5/6/8 threads without a core mask (little cores included) |
| `phone-profile.sh` | `simpleperf` profile of prompt and generation, per thread and per function |
| `burn-test.sh` | Core clocks under 1 and 4 busy threads (the ~73% clock ceiling) |
| `phone-emb4.sh` | Granite Q4_0 with the token table in Q6_K / Q4_0 / Q4_K: speed and memory |
| `phone-final.sh` | The chosen configuration (KV q8_0, n_ctx 4096, six-tool request) and its prompt cache |
| `phone-final2.sh` | Repeat of the chosen configuration, 3 interleaved rounds, with core clocks, thermal status and battery temperature before and after every run |
| `render_prompts.py` | Renders the six-tool request with a model's own chat template through `llama-server` |
| `tools_q1.txt`, `tools_q2.txt` | The six-tool prompt and the same prefix with another question |
| `summarize_opt.py` | Summary of the `phone-opt.sh` output |

Known issues, found in review (left as run):
- `opt_device.sh`: `date +%s%N` gives garbage on Android, so `wall_ms` in `*-cache.txt` is meaningless; use the
  llama.cpp timings in `*.err`. Its `--prio 0,1,2` run measured only the default (llama-bench takes one value).
- `phone-cache2.sh`: the "loaded:" line is empty (the grep does not match the server log); that the four servers
  were different is shown by slot file sizes and token counts instead.
- `phone-final.sh`: its cache part has no port-free check (the two servers there differ in cold time and slot size).
- `phone-profile.sh`: the per-CPU report fails (`--sort cpu` is not a simpleperf key).
- `burn-test.sh`: pinning to a single core fails while the kernel keeps idle big cores offline; the version here
  leaves placement to the scheduler.

## quality/

| Script | What it measures |
|---|---|
| `granite-emb4-cpu.sh`, `granite-emb4-cpu2.sh` | Granite Q4_0 candidate against the same recipe with a 4-bit token table, fast set on the CPU, task by task in turn, for a pairwise comparison |
| `granite-kvq8-cpu.sh` | The shipped Granite file with KV cache q8_0 on the CPU (tool calls, JSON), compared pairwise with the same tasks at f16 |
