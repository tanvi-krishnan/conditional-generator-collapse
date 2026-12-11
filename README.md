# Which Part of a Conditional Generator Collapses?

Code and saved results for the 9.520 project by Miaochen Jin and Tanvi Krishnan.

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

```
notebook/          Colab notebook: small live toys and the saved results
code/modemodel/    the mode model, linear in its weights (CPU, minutes)
code/sampler_only/ chains that retrain only the sampler (CPU)
code/photonsim/    full-generator chains (GPU, needs PPC and CANDELA)
code/figures/      figure scripts and statistics over seeds
results/           saved outputs that every figure and number is drawn from
```

### Code

| File | What it does | Paper |
|---|---|---|
| `code/modemodel/modemodel.py` | Sampler mode model, c_j = 1 - (1 - eta h_j)^T | Figs. 2, 4 |
| `code/modemodel/linear_toy.py` | Renderer mode model, one generation | Figs. 2, 10 |
| `code/modemodel/solvable_shape.py` | Renderer mode model over generations (common, rare, measured) | Figs. 5, 6 |
| `code/modemodel/renderer_toy.py` | Faster version of `solvable_shape.py` for the notebook | notebook Sec. 3a |
| `code/modemodel/solvable_sampler.py` | Sampler mode model with global and local modes | not in the paper |
| `code/sampler_only/tail_scan_stop.py` | Sampler-only chains, early stopping or fixed steps | Fig. 4 |
| `code/sampler_only/sampler_alpha.py` | The same with draws from the true law mixed in | Fig. 7 |
| `code/photonsim/src/shower_sampler.py` | Sampler (mixture density network over L) | Secs. 5, 6 |
| `code/photonsim/src/train_shower.py` | Renderer training (CANDELA with ln(1 + L) added) | Secs. 5, 6 |
| `code/photonsim/src/gen_from_kernel.py` | Training data for the next generation | Secs. 5, 6 |
| `code/photonsim/src/sep_test.py` | Evaluation at the reference source (writes `sep.json`) | Secs. 5, 6 |
| `code/photonsim/jobs/` | Slurm drivers: `overlay_chain.sbatch` (one chain), `cannon_hold.sbatch` (sampler held at the truth) | Secs. 6.2, 6.3 |
| `code/figures/make_schematics.py` | Pipeline and mode diagrams | Figs. 1, 2 |
| `code/figures/make_paper_figs.py` | Result figures and `numbers.json` | Figs. 3-6, 9, 10 |
| `code/figures/plot_realdata.py` | Draws from the true law mixed in, with the fitted floor | Fig. 7 |
| `code/figures/seed_stats.py`, `gap_seeds.py` | Statistics over the ten seeds | Sec. 6 |

### Results

| Folder | Contents | Paper |
|---|---|---|
| `results/chains_dec4/` | Full-generator chains, seed 0: one `round<k>/sep.json` per generation | Figs. 5, 6, 10 |
| `results/seeds/` | The same for seeds 1-9 (`ward_s1/` seed 1, `cannon/` seeds 2-9) | Figs. 5, 6, Sec. 6 |
| `results/scratch_dec4/` | Sampler-only scans, light profiles, sampler histograms, controls | Figs. 4, 6, 9 |
| `results/modemodel/` | Mode-model runs | Figs. 2, 4-6 |
| `results/sampler_alpha/` | Sampler-only chains with draws from the true law, 128 seeds, 40 generations | Fig. 7 |
| `results/ref_overlay/` | PPC light maps at the reference source | Fig. 3 |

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
