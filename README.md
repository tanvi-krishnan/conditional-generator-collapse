# Which Part of a Conditional Generator Collapses?

Code and saved results for the 9.520 project by Andy Jin and Tanvi Krishnan.

We split a conditional generator, a neural surrogate for photon propagation in IceCube, into a sampler for the
conditions and a renderer for the detector response, and retrain each on its own output.

Parts of this code were written with the help of Claude (Anthropic); see the paper's statement on the use of AI tools.

## Quick start

`notebook/mode_model_colab.ipynb` runs on Colab on a CPU in about five minutes. Each section runs a small live toy and then loads the
saved network results and prints the paper's numbers from them.

1. Mode A: the mode-model sampler (Fig. 4a, reproduced exactly), then the saved sampler-only network chains.
2. Mixing in draws from the true law: a mode-model toy, then the saved network run behind Fig. 7.
3. Mode B and the coupling: a fast renderer mode model (`code/modemodel/renderer_toy.py`), then the ten saved
   full-generator seeds (response to L, gap share, total light and the retrained against held sampler comparison).

[Open in Colab](https://colab.research.google.com/github/tanvi-krishnan/conditional-generator-collapse/blob/main/notebook/mode_model_colab.ipynb)

## Redraw the paper figures

Every figure is drawn from the saved results in `results/`, in seconds and without retraining.

```
pip install numpy matplotlib
python code/figures/make_schematics.py out/          # Fig. 1 (pipeline), Fig. 2 (modes of the mode model)
python code/figures/make_paper_figs.py out/          # Figs. 3-6, 9, 10 and numbers.json
python code/figures/plot_realdata.py results/sampler_alpha/alpha_f0.02_s128_r40.json out/fig_realdata.png   # Fig. 7
python code/figures/seed_stats.py results 20         # statistics over the ten seeds quoted in Sec. 6
python code/figures/gap_seeds.py 20                  # gap share and mean position over the ten seeds (run from the repo root)
```

## Layout

| Path | Contents |
|---|---|
| `notebook/` | Colab notebook |
| `code/photonsim/src/` | Full-generator chains: sampler (mixture density network, `shower_sampler.py`), renderer training (`train_shower.py`), training data from the previous generation (`gen_from_kernel.py`), evaluation at the reference source (`sep_test.py`) |
| `code/photonsim/jobs/` | Slurm drivers. `overlay_chain.sbatch` runs one chain; `cannon_hold.sbatch` holds the sampler at the truth; `overlay_chain_fresh.sbatch` mixes in new PPC simulations |
| `code/sampler_only/` | Sampler-only chains: `tail_scan_stop.py` (early stopping and fixed steps, Fig. 4), `sampler_alpha.py` (draws from the true law mixed in, Fig. 7) |
| `code/modemodel/` | Mode model: `modemodel.py` (sampler, Figs. 2 and 4), `andy/solvable_shape.py` and `andy/linear_toy.py` (renderer, Figs. 5, 6 and 10), `renderer_toy.py` (binned, faster renderer toy for the notebook) |
| `code/figures/` | Figure scripts and the seed statistics |
| `results/chains_dec4/`, `results/seeds/` | Per-generation evaluation (`sep.json`) of every full-generator chain and seed |
| `results/scratch_dec4/` | Sampler-only scans, light profiles, controls |
| `results/modemodel/` | Mode-model runs |
| `results/sampler_alpha/` | Sampler-only run with draws from the true law mixed in, 128 seeds, 40 generations |
| `results/ref_overlay/` | PPC light maps at the reference source (Fig. 3) |

## Rerunning the chains

The full-generator chains need a GPU, the photon simulation PPC and the renderer CANDELA, which are not included.
CANDELA is used unchanged at commit `bb5ed0a` as a dependency; the separation enters as one added input,
ln(1 + L), in `train_shower.py`. PPC is the `candela` branch of a fork of `icecube/ppc`. One generation takes
about 40 minutes on one RTX 5090, so a 20-generation chain takes about 13 GPU-hours. The paths in the job
scripts point to our cluster storage and set `COLLAPSE_BASE` in `code/photonsim/jobs/env.sh`.

The sampler-only chains and the mode model run on CPUs:

```
python code/modemodel/modemodel.py sampler out.json --T 130 800 1300 30000 --seeds 16 --eta 0.3
SRC=code/photonsim/src python code/sampler_only/sampler_alpha.py out.json --f 0.02 --alpha 0 0.05 0.1 0.25 0.5 --seeds 128 --rounds 40
```
