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
python code/figures/make_paper_figs.py out/          # Figs. 3-6, 8, 9 and numbers.json
python code/figures/plot_realdata.py results/sampler_alpha/alpha_f0.02_s128_r40.json out/fig_realdata.png   # Fig. 7
python code/figures/seed_stats.py results 20         # statistics over the ten seeds quoted in Sec. 6
python code/figures/gap_seeds.py 20                  # gap share and mean position over the ten seeds (run from the repo root)
```

## Where each part of the paper lives

| Paper | Figure | Code | Saved results |
|---|---|---|---|
| Sec. 3, the generator in two parts | Fig. 1 | `code/figures/make_schematics.py` | |
| Sec. 4 and App. A, the mode model | Fig. 2 | `code/modemodel/modemodel.py` (sampler), `linear_toy.py` (renderer), drawn by `code/figures/make_schematics.py` | `results/modemodel/` |
| Sec. 5 and App. B, setup and networks | Fig. 3 | `code/photonsim/src/` (sampler `shower_sampler.py`, renderer `train_shower.py`, next generation's data `gen_from_kernel.py`, evaluation `sep_test.py`), `code/photonsim/jobs/` | `results/ref_overlay/` |
| Sec. 6.1, mode A | Fig. 4 | `code/sampler_only/tail_scan_stop.py` (network), `code/modemodel/modemodel.py` (mode model) | `results/scratch_dec4/` |
| Sec. 6.2, mode B | Fig. 5 | `code/photonsim/jobs/cannon_hold.sbatch` (sampler held), `code/modemodel/solvable_shape.py` (mode model) | `results/chains_dec4/`, `results/seeds/`, `results/modemodel/solvable_shape.json` |
| Sec. 6.3, A to B | Fig. 6 | `code/photonsim/jobs/overlay_chain.sbatch` (both retrained), `code/modemodel/solvable_shape.py` | as for Sec. 6.2 |
| Sec. 6.4, draws from the true law | Fig. 7 | `code/sampler_only/sampler_alpha.py` (sampler alone, 128 seeds), floor formula fitted in `code/figures/plot_realdata.py` | `results/sampler_alpha/` |
| Sec. 6, statistics over ten seeds | | `code/figures/seed_stats.py`, `code/figures/gap_seeds.py` | `results/chains_dec4/` (seed 0), `results/seeds/` (seeds 1-9) |
| App. C, controls and fixed design | Figs. 8, 9 | `code/photonsim/src/`, `code/modemodel/linear_toy.py` | `results/scratch_dec4/control_test.json`, `results/chains_dec4/*_fixedL`, `results/modemodel/linear_toy.json` |

Figs. 3-6, 8 and 9 are drawn by `code/figures/make_paper_figs.py`, Fig. 7 by `code/figures/plot_realdata.py`.
`code/modemodel/renderer_toy.py` is a faster version of `solvable_shape.py` for the notebook.

### Folders

```
notebook/          Colab notebook: small live toys and the saved results
code/modemodel/    the mode model, linear in its weights (CPU, minutes)
code/sampler_only/ chains that retrain only the sampler (CPU)
code/photonsim/    full-generator chains (GPU, needs PPC and CANDELA)
code/figures/      figure scripts and statistics over seeds
results/           saved outputs that every figure and number is drawn from
```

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
