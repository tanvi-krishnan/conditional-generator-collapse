#!/bin/bash
# PPC reference for the overlay model (two E/2 FLUKA showers a distance L apart, src/separation.py):
# at the fixed source (0, 0, -300) with a horizontal axis, at each L of LS, N showers at each of
# 10 and 100 TeV and N/2 at 1 PeV (the 1 PeV sources cost most). Output data/ref_overlay/L<L>/E<e>/fluka.
# Seeds 400 + 2j for the j-th (L, energy) folder, shared with no table or other reference.
#   sbatch jobs/overlay_reference.sbatch          (WARD: jobs/ward_run.sh ref_overlay jobs/overlay_reference.sbatch)
#   SMOKE=1: 4 showers per folder, in data/ref_overlay_smoke
#SBATCH -J ref_overlay
#SBATCH -A arguelles_delgado_lab
#SBATCH -p arguelles_delgado_h100,gpu_h200
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.log
set -euo pipefail
source jobs/env.sh   # D, P, Python and PPC_BUILD for this machine (jobs start in photonsim/)
export PPC_DIR=$PPC_BUILD
source $P/jobs/gpu_check.sh
LS=${LS:-"0.2 2 10 40"}; N=${N:-200}; ROOT=$P/data/ref_overlay
[ "${SMOKE:-0}" = 1 ] && { N=8; ROOT=$P/data/ref_overlay_smoke; }
J=0
for E in 1e4 1e5 1e6; do
    NS=$N; [ $E = 1e6 ] && NS=$((N / 2))
    for L in $LS; do
        R=$ROOT/L$L/E$E; SEED=$((400 + 2 * J)); J=$((J + 1))
        [ -d $R/fluka ] && continue
        mkdir -p $R
        python $P/src/ref_configs.py $R/configs.json $NS $E --z -300
        SECONDS=0
        python $P/src/hadronic_tables.py --shape fluka --overlay fixed:$L --shower_seed $SEED --seed $SEED --device 0 \
            --n_configs $NS --configs_from $R/configs.json --photons_per_cfg 234000 \
            --e_min 1e2 --e_max 1e6 --output $R/fluka 2>&1 | tr '\r' '\n' | awk '/Building/ {if (++n % 200) next} {print}'
        echo "L $L m, E $E GeV: ${SECONDS} s for $NS sources"
    done
done
