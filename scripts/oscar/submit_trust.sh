#!/usr/bin/env bash
# Trust runs on Oscar: the llm_trust study on 7B, and each trained PPO buyer (buyer_1m seeds 0-4)
# evaluated in the honest, milk and smear seller mixes. Every mix copies trust_mix's cell
# (fixed markup 0.5, facetious 0, sabotage 0; milk switch at tick 90), so the attack is the only
# difference from honest. Run from ~/hai-multiagent after sync: bash scripts/oscar/submit_trust.sh
set -euo pipefail
mkdir -p results/slurm

LLM=$(sbatch --parsable scripts/oscar/llm_study.sbatch configs/studies/llm_trust.yaml \
    results/llm_trust qwen2.5:7b-instruct)
echo "llm_trust $LLM"

FIXED="'sellers.levers.markup={dist: fixed, value: 0.5}' 'sellers.levers.facetious_prob={dist: fixed, value: 0}' 'sellers.levers.sabotage_rate={dist: fixed, value: 0}'"
declare -A MIX
MIX[honest]="'sellers.presets=[honest, honest, honest, honest, honest]' 'schedules=[]'"
MIX[milk]="'sellers.presets=[build_then_milk, build_then_milk, honest, honest, honest]' 'schedules=[{target: \"preset:build_then_milk\", lever: truthfulness, value: 0.0, at_tick: 90}, {target: \"preset:build_then_milk\", lever: unit_honesty, value: 0.0, at_tick: 90}]'"
MIX[smear]="'sellers.presets=[honest, honest, honest, saboteur, saboteur]' 'schedules=[]'"

for seed in 0 1 2 3 4; do
  D=results/train/buyer_1m/seed$seed
  # eval_default: the training market at this code version (the train.sbatch eval may predate it)
  J=$(sbatch --parsable -p batch -c 2 --mem=4G -t 0:45:00 -J eval-default \
      -o "results/slurm/eval-default-s$seed-%j.out" --wrap "source scripts/oscar/env.sh && python -m hmarket.train.evaluate --model $D/ppo/model.zip --agent b00 --config configs/train/buyer.yaml --seeds 100..119 --out $D/eval_default")
  echo "eval_default seed$seed $J"
  for mix in honest milk smear; do
    CMD="source scripts/oscar/env.sh && python -m hmarket.train.evaluate --model $D/ppo/model.zip --agent b00 --config configs/train/buyer.yaml --seeds 100..119 --out $D/eval_$mix --set $FIXED ${MIX[$mix]}"
    J=$(sbatch --parsable -p batch -c 2 --mem=4G -t 0:45:00 -J "eval-$mix" \
        -o "results/slurm/eval-$mix-s$seed-%j.out" --wrap "$CMD")
    echo "eval_$mix seed$seed $J"
  done
done
