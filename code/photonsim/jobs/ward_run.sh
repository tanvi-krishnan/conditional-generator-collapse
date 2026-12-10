#!/bin/bash
# Run a job script on WARD, which has no Slurm. From photonsim/:
#   jobs/ward_run.sh <name> [VAR=value ...] jobs/<script>.sbatch [args]
#   jobs/ward_run.sh tables_b0 jobs/tables_batch.sbatch 0 4096
#   jobs/ward_run.sh chain_f0.1 F=0.1 SEED=0 ALPHA=0.25 jobs/chain.sbatch 1 12
#   jobs/ward_run.sh ref1000 ARRAY="0 4 8" jobs/ppc_reference_1000.sbatch    (array tasks, in turn)
# The job runs detached in tmux session <name> and logs to logs/<name>.log. Jobs wait for one
# another on logs/.gpu.lock, so any number can be started and they use the one GPU in turn.
set -euo pipefail
NAME=$1; shift
cd "$(dirname "$0")/.."
mkdir -p logs
VARS=(); while [[ "${1:-}" == *=* ]]; do VARS+=("$1"); shift; done
CMD="for T in \${ARRAY:-none}; do [ \$T = none ] || export SLURM_ARRAY_TASK_ID=\$T; bash $(printf '%q ' "$@"); done"
ENVS=""; [ ${#VARS[@]} = 0 ] || ENVS=$(printf '%q ' "${VARS[@]}")
tmux new-session -d -s "$NAME" \
    "env $ENVS flock logs/.gpu.lock bash -c $(printf '%q' "$CMD") > logs/$NAME.log 2>&1"
echo "started tmux session $NAME, log logs/$NAME.log"
