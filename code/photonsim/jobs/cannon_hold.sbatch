#!/bin/bash
# Held chain of one seed on Cannon: copy the retrained chain's round-0 renderer (same seed, same PPC data),
# then run jobs/overlay_chain.sbatch 0 20 with HOLD (the sampler is refit to the truth every round).
# Submit from photonsim/ with COLLAPSE_BASE set, after the retrained chain's round 0 (afterok).
#SBATCH -J overlay_hold
#SBATCH -A arguelles_delgado_lab
#SBATCH -p arguelles_delgado_h100,gpu_h200
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.log
set -euo pipefail
: ${SEED:?} ${COLLAPSE_BASE:?}
C=$COLLAPSE_BASE/photonsim/data/overlay_chains
T0=$C/f0.02_s${SEED}_steps8000/round0; H0=$C/hold_tail_0.02_s${SEED}_steps8000/round0
mkdir -p $H0
for f in kernel.pt kernel.pt.steps.csv train.log kernel.pt.eval.json eval.log; do cp -n $T0/$f $H0/; done
HOLD=tail:0.02 SEED=$SEED exec bash jobs/overlay_chain.sbatch 0 20
