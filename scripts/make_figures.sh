#!/usr/bin/env bash
# Regenerate the paper's trust figures from results/*/metrics.csv (run from the repo root).
set -euo pipefail
PY=.venv/bin/python; M=hmarket.analysis.figures; F=paper/figures
$PY -m $M --metrics results/trust_models/metrics.csv --x t:buyers --hue t:sellers --metric buyer_surplus --out $F/trust_models_surplus.pdf
$PY -m $M --metrics results/trust_models/metrics.csv --x t:buyers --hue t:sellers --metric dishonest_purchase_share --out $F/trust_models_dishonest.pdf
for c in skeptic tran_cohen; do
  $PY -m $M --metrics results/trust_mix/metrics.csv --x t:share --metric 'surplus_*' --where t:careful=$c --where t:sellers=milk --out $F/trust_mix_$c.pdf
done
