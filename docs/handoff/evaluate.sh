#!/usr/bin/env bash
set -euo pipefail
source /home/patratsky/expert_handoff_20261211/env.sh
if [[ $# -lt 1 ]]; then
  echo 'Usage: bash evaluate.sh PRODUCT [OUTPUT_DIRECTORY] [--prepare-only]' >&2
  exit 2
fi
product=$1
shift
if [[ $# -gt 0 && $1 != --* ]]; then
  output=$1
  shift
else
  output="$EXPERT_ROOT/runs/${product}-$(date +%Y%m%d-%H%M%S)-$$"
fi
checkpoint=$("$PPO_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["checkpoint"])' "$EXPERT_ROOT/code/ppo/evaluation_profiles/weights.json" "$product")
exec "$PPO_PYTHON" "$EXPERT_ROOT/code/ppo/evaluate_expert.py" --product "$product" --checkpoint "$checkpoint" --output "$output" "$@"
