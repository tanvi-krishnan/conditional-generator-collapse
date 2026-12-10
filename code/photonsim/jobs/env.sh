# Sourced by every job: where the project lives on this machine, its Python, and its PPC build.
# Sets D (the 9520_collapse folder), P (photonsim), PPC_BUILD (the PPC tree built for this GPU,
# for jobs that run PPC: export PPC_DIR=$PPC_BUILD) and SUBMIT (how a job starts the next one).
#   Cannon (FASRC): Tanvi's tree on lab storage, conda env candela-9520, PPC for the H200 (sm_90), Slurm.
#   WARD (workstation, one RTX 5090, no Slurm): a venv, PPC for sm_120. Start jobs with
#     jobs/ward_run.sh, which runs them one at a time on the GPU.
# COLLAPSE_BASE overrides D on either machine.
case "$(hostname -s)" in
    WARD)
        D=${COLLAPSE_BASE:-$HOME/Desktop/Projects/model-collapse-candela/9520_collapse}
        source $D/../.venv/bin/activate
        PPC_BUILD=ppc_sm120; SUBMIT=bash ;;
    *)
        D=${COLLAPSE_BASE:-/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/tkrishnan/9520_collapse}
        module load cuda/12.4.1-fasrc01 gcc/13.2.0-fasrc01   # gcc: torch.compile needs C++20
        if [ -r ~/lab_dir/miniconda3/etc/profile.d/conda.sh ]; then
            source ~/lab_dir/miniconda3/etc/profile.d/conda.sh
            conda activate candela-9520
        else   # another user: Tanvi's environment is readable but her conda cannot be activated, so use it by path
            export CONDA_PREFIX=/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/tkrishnan/miniconda3/envs/candela-9520
            export PATH=$CONDA_PREFIX/bin:$PATH
        fi
        PPC_BUILD=ppc_sm90; SUBMIT=sbatch ;;
esac
P=$D/photonsim
export PYTHONPATH=$D/repos/candela
