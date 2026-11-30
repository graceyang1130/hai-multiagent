#!/usr/bin/env bash
# Submit the full set of Oscar runs (docs/oscar.md section 6, step 4) and print the job ids.
# Run on Oscar from ~/hai-multiagent:  ssh oscar 'cd hai-multiagent && bash scripts/oscar/submit_all.sh'
# Chain: ablation -> BC -> PPO array (afterok). Focus sweeps and the LLM study are independent.
# PPO walltime: the 2026-11-30 smoke ran 2,048 steps in 32 s (64 steps/s, Xeon 8268), so 1M steps
# is about 4.3 h; 7 h leaves ~50% headroom plus the 20-seed evaluation (~4 min).
set -euo pipefail
cd ~/hai-multiagent
mkdir -p results/slurm
LOG='results/slurm/%x-%j.out'
WRAP='source scripts/oscar/env.sh &&'
sub() { sbatch --parsable "$@"; }   # job scripts set their own partition

ABL=$(sub scripts/oscar/study.sbatch configs/studies/ablation.yaml results/ablation)
BC=$(sub -p batch -J bc -c 4 --mem=16G -t 2:00:00 -o "$LOG" --dependency=afterok:$ABL \
    --wrap "$WRAP python -m hmarket.train.bc --runs results/ablation/index.csv --role buyer --config configs/train/buyer.yaml --out results/train/bc")
PPO=$(sub -t 7:00:00 --dependency=afterok:$BC \
    scripts/oscar/train.sbatch buyer_1m configs/train/buyer.yaml b00 1000000 results/train/bc/model.zip)
SWEEPS=""
for s in diffusion facetious adversarial; do
    id=$(sub -p batch -J "sweep-$s" -c 16 --mem=32G -t 3:00:00 -o "$LOG" \
        --wrap "$WRAP python -m hmarket.sweeps.run --base configs/base.yaml --sweep configs/sweeps/$s.yaml --out results/$s --workers 16 && python -m hmarket.analysis.table --index results/$s/index.csv")
    SWEEPS="$SWEEPS $s=$id"
done
LLM=$(sub scripts/oscar/llm_study.sbatch configs/studies/llm_small.yaml results/llm_small qwen2.5:7b-instruct)

echo "ablation=$ABL bc=$BC ppo=${PPO}_[0-4]$SWEEPS llm=$LLM"
