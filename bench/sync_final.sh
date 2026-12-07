#!/usr/bin/env bash
# Pull the final round's results from the three pods into bench/results (2026-11-08). Each file has one owner pod:
#   stue-big   235B rounds and probes, Qwen3-VL-8B/32B vLLM probes and blind rounds, greedy 8B-Thinking rows
#   stue-a100  transformers rounds (Qwen2.5-VL-32B uni1, Qwen3-VL-32B nat1), photo plates and their verification
#   stue-tail  Thinking models and Qwen3.6-27B
# usage: bash sync_final.sh [big] [a100] [tail]     (default: all three)
cd "$(dirname "$0")"
pull() {  # pull <host> <remote paths...>: tar on the pod, unpack here (only files that exist are sent)
    local host=$1; shift
    ssh -o ConnectTimeout=20 "$host" "cd /workspace/stue/bench && ls -d $* 2>/dev/null | tar -cf - -T -" | tar -xf - && echo "$host ok"
}
for h in ${*:-big a100 tail}; do
    case $h in
      big)  pull stue-big "results/research/fin1__*.jsonl results/research/fin1g__*.jsonl results/priority_right__*__qwen3vl235b.jsonl results/priority_right__blind1__*.jsonl" ;;
      a100) pull stue-a100 "results/priority_right__uni1__qwen25vl32b.jsonl results/priority_right__nat1__qwen3vl32b.jsonl results/research/photo_aug/verify.json results/research/photo_aug/*.png" ;;
      tail) pull stue-tail "results/research/fin1__qwen3vl*_think.jsonl results/research/fin1__qwen36_27b.jsonl results/priority_right__*__qwen36_27b.jsonl" ;;
    esac
done
