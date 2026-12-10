#!/bin/bash
# One batch of FLUKA training tables, 100 GeV to 1 PeV, on one H200.
#   sbatch jobs/tables_batch.sbatch <k> <n_sources>              single showers, batch k
#   DOUBLE=1 sbatch jobs/tables_batch.sbatch <k> <n_sources>     tau-neutrino double cascades
#   OVERLAY=<spec> sbatch jobs/tables_batch.sbatch <k> <n_sources>   two E/2 showers a distance L apart
#       (src/separation.py; --seed 70+2k --shower_seed 70+k), in data/tables_1PeV/overlay_<spec>_b<k>_n<n>
#   SMOKE=1 [DOUBLE=1] sbatch -t 00:30:00 jobs/tables_batch.sbatch 0 0
#       5 sources at each of 1, 10, 100 TeV and 1 PeV at the fixed reference point
# Batch k of singles uses --seed 10+2k --shower_seed 10+k (k <= 14), doubles --seed 50+2k
# --shower_seed 50+k (generate_tables also uses --seed + 1, and 42-43 for validation sources). The
# 300 TeV tables used 0-5 and shower seeds 0-2, the references 100-103. Only single batch 0 keeps
# validation sources (seeds 42-43). Doubles have none: mix_caches.py moves some to validation.
# PPC uses one GPU and about 0.2 core (measured, MaxRSS 2.45 GB).
#SBATCH -J tables_fluka
#SBATCH -A arguelles_delgado_lab
#SBATCH -p arguelles_delgado_h100,gpu_h200
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x_%j.log
set -euo pipefail
K=$1; N=$2
source jobs/env.sh   # D, P, Python and PPC_BUILD for this machine (jobs start in photonsim/)
export PPC_DIR=$PPC_BUILD
source $P/jobs/gpu_check.sh
if [ "${DOUBLE:-0}" = 1 ]; then KIND=double; S=$((50 + K)); EXTRA=--double
elif [ -n "${OVERLAY:-}" ]; then KIND=overlay_${OVERLAY//:/_}; S=$((70 + K)); EXTRA="--overlay $OVERLAY"
else KIND=fluka; S=$((10 + K)); EXTRA=; fi
VAL=$([ "$K" = 0 ] && [ "$KIND" != double ] && echo 0.0625 || echo 0)
if [ "${SMOKE:-0}" = 1 ]; then
    OUT=$P/data/tables_smoke/${KIND}
    mkdir -p $OUT.cfg && python $P/src/ref_configs.py $OUT.cfg/configs.json 5 1e3 1e4 1e5 1e6
    SRC="--n_configs 20 --configs_from $OUT.cfg/configs.json"
else
    OUT=$P/data/tables_1PeV/${KIND}_b${K}_n${N}
    SRC="--n_configs $N --seed $((S + K)) --val_frac $VAL"
fi
echo "$KIND batch $K on $(nvidia-smi --query-gpu=name --format=csv,noheader): shower_seed $S -> $OUT"
SECONDS=0
python $P/src/hadronic_tables.py --shape fluka $EXTRA --shower_seed $S --device 0 $SRC \
    --photons_per_cfg 234000 --e_min 1e2 --e_max 1e6 \
    --output $OUT 2>&1 | tr '\r' '\n' | awk '/Building/ {if (++n % 200) next} {print}'
echo "tables: ${SECONDS} s"
