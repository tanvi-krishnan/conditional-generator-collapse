#!/bin/bash
# Submit retrained + held chains for the given seeds on Cannon. usage: cannon_submit_seeds.sh 3 4 5 ...
set -euo pipefail
export COLLAPSE_BASE=/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/tkrishnan/9520_collapse/overlay_runs/9520_collapse
cd $COLLAPSE_BASE/photonsim; mkdir -p logs
for S in "$@"; do
    J=$(F=0.02 SEED=$S sbatch --parsable -J overlay_f0.02_s$S jobs/overlay_chain.sbatch 0 20)
    H=$(SEED=$S sbatch --parsable -J overlay_hold_s$S --dependency=afterok:$J $COLLAPSE_BASE/../cannon_hold.sbatch)
    echo "seed $S: retrained round0 $J, held $H (after $J)"
done
