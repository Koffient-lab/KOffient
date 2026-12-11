#!/usr/bin/env bash
# Repeat of the chosen configuration (phone-final.sh, first part): round 1 gave Granite generation 17.9 tok/s,
# round 2 21.9. Three interleaved rounds, Granite q4_0-emb-q4_0-imat-ffn_down-q4_0 and Qwen3 q4_k_m-tied,
# KV q8_0, n_ctx 4096, six-tool request, load without mmap, 4 threads. Core clocks, thermal status and battery
# temperature are logged before and after every run to see where the spread comes from.
set -u
export ANDROID_HOME='C:\Android' PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1
ADB=/c/Android/platform-tools/adb.exe
PY=/c/koffient-work/venv/Scripts/python.exe
LOG=/c/koffient-work/results/logs/phone-final2.log
G='C:\koffient-work\models\granite-4.0-1b\6a7381b\granite-4.0-1b-q4_0-emb-q4_0-imat-ffn_down-q4_0.gguf'
Q='C:\koffient-work\release\qwen3-0.6b-q4_k_m-tied\qwen3-0.6b-tied-q4_k_m-tied.gguf'
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }
state() {
  "$ADB" shell 'echo "thermal $(dumpsys thermalservice 2>/dev/null | grep -m1 "Thermal Status" | tr -dc 0-9)" \
    "batt_dC $(dumpsys battery | grep temperature | tr -dc 0-9)" \
    "MHz $(for p in 0 4 7; do echo -n "$(( $(cat /sys/devices/system/cpu/cpufreq/policy$p/scaling_cur_freq) / 1000 )) "; done)"' \
    < /dev/null
}
say "start"
for round in 1 2 3; do
  for m in "$G" "$Q"; do
    say "round $round: $(basename "$m") | before: $(state)"
    "$PY" -I -m koffient_tooling bench run --work-dir 'C:\koffient-work' --build android-arm64-dotprod --model "$m" \
      --load-mode none --threads 4 --skip-cold --timeout 1800 --n-ctx 4096 --kv-cache-type q8_0 \
      --prompt-file ttft_tools_en.txt --label "phone-final2-r$round" >> "$LOG" 2>&1
    rc=$?
    say "done (exit $rc) | after: $(state)"
    "$ADB" shell "rm -rf /data/local/tmp/koffient/runner/models" < /dev/null
    sleep 90
  done
done
say "all done"
