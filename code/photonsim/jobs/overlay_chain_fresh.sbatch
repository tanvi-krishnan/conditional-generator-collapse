#!/bin/bash
# One round of a self-training chain of the overlay model (two E/2 showers a distance L apart, the
# renderer's only extra input being L), then the next round. From photonsim/:
#   F=0.02 SEED=0 sbatch jobs/overlay_chain.sbatch 0 20     (WARD: jobs/ward_run.sh chain F=0.02 jobs/overlay_chain.sbatch 0 20)
# Round 0: the renderer is trained on PPC with L log-uniform from 0.2 to 100 m (data/tables_1PeV/
# overlay_loguniform_0.2_100_b0_n4096), the sampler is fit to separations drawn from the truth tail:F
# (bulk around 2 m, a share F around 40 m, src/separation.py) at those sources' energies. Round k+1
# is trained only on what round k generates at the same sources: round k's sampler draws L, round k's
# renderer the light. No fresh PPC data. Every round is scored on the 256 held-out PPC sources
# (eval_kernel.py) and at the fixed-L PPC reference with the sampler's tail share (sep_test.py).
# HOLD=<spec> (control): every round's sampler is fit to fresh draws from that separation spec (e.g.
# loguniform:0.2:100), so only the light is recycled and the renderer's coverage in L never thins. F is unused.
# FIXED_L=1 (control): every round generates with round 0's sampler and one seed, so each source keeps the
# same L in every round (a fixed design). Output folder gets the suffix _fixedL.
# TRUTH0=<spec>: the chain's truth for L in place of tail:F (e.g. decay:30:100); folder truth_<spec>_... F is unused.
# EXACT=decay:<LMAX>: the sampler is the decay-length law with its one parameter refit exactly each round (no network).
# PPC0=<cache> TAG=<name>: another round-0 PPC cache (e.g. all sources at one position); folder suffix _<name>.
# KEEP=<cache> ALPHA=<a>: kept real data. A fraction a of the training sources (the same ones every round) keeps
# PPC light and a real separation from <cache>, a PPC cache of the same sources (gen_from_kernel.py --keep). Folder suffix _keep<a>.
# FRESH_DIR=<dir> ALPHA=<a> (copy overlay_chain_fresh.sbatch): fresh real data. Each round K >= 1 a fraction a of the
# training sources is replaced by PPC sources never used before in the chain, the K-th slice of the pool of caches
# <dir>/fresh_tail_0.02_s*_n4096 in seed order (gen_from_kernel.py --fresh). Folder suffix _fresh<a>.
# Steps already done are skipped. STEPS is the renderer's training steps per round.
#   Output data/overlay_chains/f<F>_s<SEED>_steps<STEPS>/round<k>.   SMOKE=1: 50 steps, 40+40 sources.
#SBATCH -J overlay_chain
#SBATCH -A arguelles_delgado_lab
#SBATCH -p arguelles_delgado_h100,gpu_h200,gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.log
set -euo pipefail
K=$1; LAST=$2
source jobs/env.sh   # D, P, Python and PPC_BUILD for this machine (jobs start in photonsim/)
export SHOWER_INPUTS=sep
HOLD=${HOLD:-}; [ -n "$HOLD" ] && F=${F:-0}
TRUTH0=${TRUTH0:-}; [ -n "$TRUTH0" ] && F=${F:-0}
F=${F:?set F, the tail share (e.g. 0.02)}; SEED=${SEED:-0}; STEPS=${STEPS:-8000}
PPC0=${PPC0:-$P/data/tables_1PeV/overlay_loguniform_0.2_100_b0_n4096}
REF=$P/data/ref_overlay
BASE=$P/data/overlay_chains; LIMIT=""; SAMPSTEPS=""; CAP=""
if [ "${SMOKE:-0}" = 1 ]; then
    BASE=$P/data/overlay_chains_smoke; STEPS=50; LIMIT="--limit 40"; SAMPSTEPS="--steps 200"
    CAP="--steps_per_epoch 50 --val_steps 1"; REF=$P/data/ref_overlay_smoke
fi
S=$BASE/f${F}_s${SEED}_steps$STEPS
[ -z "$HOLD" ] || S=$BASE/hold_${HOLD//:/_}_s${SEED}_steps$STEPS
[ -z "$TRUTH0" ] || S=$BASE/truth_${TRUTH0//:/_}_s${SEED}_steps$STEPS
FIXED_L=${FIXED_L:-0}; [ "$FIXED_L" != 1 ] || S=${S}_fixedL
TAG=${TAG:-}; [ -z "$TAG" ] || S=${S}_$TAG
KEEP=${KEEP:-}; ALPHA=${ALPHA:-0}; KARG=""
[ -z "$KEEP" ] || { S=${S}_keep$ALPHA; [ "$ALPHA" = 0 ] || KARG="--keep $KEEP --alpha $ALPHA --keep_seed $SEED"; }
FRESH_DIR=${FRESH_DIR:-}
if [ -n "$FRESH_DIR" ]; then
    [ -z "$KEEP" ] || { echo "FRESH_DIR and KEEP exclude each other"; exit 1; }
    S=${S}_fresh$ALPHA
    [ "$ALPHA" = 0 ] || KARG="--alpha $ALPHA --round $K --fresh $(ls -d $FRESH_DIR/${FRESH_GLOB:-fresh_tail_0.02_s*_n4096} | sort -V | tr '\n' ' ')"
fi
EXACT=${EXACT:-}; XARG=""; [ -z "$EXACT" ] || XARG="--exact $EXACT"
source $P/jobs/gpu_check.sh
echo "overlay chain F=$F HOLD=${HOLD:-none} SEED=$SEED STEPS=$STEPS round $K of $LAST on $(hostname -s), $(nvidia-smi --query-gpu=name --format=csv,noheader)"
SECONDS=0
R=$S/round$K
mkdir -p $R
if [ "$K" = 0 ]; then
    DATA=$PPC0; TRUTH="--truth ${TRUTH0:-tail:$F}"
else
    PREV=$S/round$((K - 1)); DATA=$R/data; TRUTH=""
    GSAMP=$PREV/sampler.pt; GSEED=$((1000 * SEED + K))
    [ "$FIXED_L" != 1 ] || { GSAMP=$S/round0/sampler.pt; GSEED=$((1000 * SEED + 1)); }
    [ -f $DATA/meta.json ] || python $P/src/gen_from_kernel.py $PREV/kernel.pt $PPC0 $DATA \
        --sampler $GSAMP --seed $GSEED $LIMIT $KARG | tee $R/gen.log
fi
[ -z "$HOLD" ] || TRUTH="--truth $HOLD"
[ -f $R/sampler.pt ] || python $P/src/shower_sampler.py fit $R/sampler.pt $DATA $TRUTH $SAMPSTEPS $XARG --seed $((100 * SEED + K)) | tee $R/sampler.log
if [ ! -f $R/kernel.pt ]; then
    NTR=$(python -c "import json; print(len(json.load(open('$DATA/meta.json'))['train_config_ids']))")
    EP=$(( (STEPS + (NTR + 15) / 16 - 1) / ((NTR + 15) / 16) ))
    echo "== round $K: renderer on $NTR training sources, $EP epochs"
    T0=$SECONDS
    python $P/src/train_shower.py --cache_dir $DATA --output $R/kernel.pt --epochs $EP $CAP \
        --n_workers ${NWORKERS:-$(( ${SLURM_CPUS_PER_TASK:-4} - 1 ))} --seed $SEED 2>&1 \
        | tr '\r' '\n' | grep -v "it/s" | grep -v "^\s*$" > $R/train.log
    grep -E "Best val" $R/train.log || true
    echo "== round $K: renderer training $((SECONDS - T0)) s"
fi
[ -f $R/kernel.pt.eval.json ] || python $P/src/eval_kernel.py $PPC0 $R/kernel.pt | tee $R/eval.log
[ -f $R/sep.json ] || python $P/src/sep_test.py $REF $R/sep.json $R/kernel.pt $R/sampler.pt | tee $R/sep.log
[ "$K" -lt 2 ] || [ "${KEEP_DATA:-0}" = 1 ] || rm -rf $S/round$((K - 1))/data/*_blocks.bin   # generated light maps: about 30 GB a round
echo "== round $K: ${SECONDS} s"
if [ "$K" -lt "$LAST" ]; then
    NEXT="sbatch --parsable -J overlay_fresh${ALPHA}_s$SEED"; [ $SUBMIT = sbatch ] || NEXT=bash   # no Slurm: run on
    exec env -u GPU_RETRY -u GPU_EXCLUDE F=$F HOLD=$HOLD TRUTH0=$TRUTH0 EXACT=$EXACT FIXED_L=$FIXED_L TAG=$TAG KEEP=$KEEP FRESH_DIR=$FRESH_DIR ${FRESH_GLOB:+FRESH_GLOB=$FRESH_GLOB} ALPHA=$ALPHA PPC0=$PPC0 SEED=$SEED STEPS=$STEPS SMOKE=${SMOKE:-0} KEEP_DATA=${KEEP_DATA:-0} ${NWORKERS:+NWORKERS=$NWORKERS} $NEXT \
        $P/jobs/overlay_chain_fresh.sbatch $((K + 1)) $LAST
fi
