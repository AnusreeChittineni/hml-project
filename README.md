# numsense: do machines see structure in number?

Code for the combined HML project proposal (see [PROPOSAL.md](PROPOSAL.md)):

1. **Do machines use grouping or multiplication** when items are arranged in groups or grids, as
   people do?
2. **Do CNNs, vision transformers and multimodal models represent numbers the same way?** Same
   stimuli and same pipeline, from dots to real photos and an extended range. Does internal number
   sensitivity predict behavioural counting?

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows (macOS/Linux: .venv/bin/python)
```

If pip or downloads fail with `CERTIFICATE_VERIFY_FAILED` (corporate or campus proxy), add
`--use-feature=truststore` to the pip command. The package itself loads `truststore` so that HF and
torchvision downloads use the OS certificate store.

## Run

```bash
.venv/Scripts/python -m numsense all -c configs/smoke.yaml                  # quick end-to-end check
.venv/Scripts/python -m numsense all -c configs/default.yaml --keep-awake   # full experiment
```

`all` = `data` → `train-counter` → `extract` → `vlm` → `analyze`. Every step caches its output and
can be run alone. `--force` rebuilds cached outputs; `--keep-awake` stops Windows idle-sleep while
the process runs.

| command | does | output |
|---|---|---|
| `stimuli` | renders the synthetic arrays | `data/stimuli/<run>/` |
| `data` | `stimuli` + real datasets → combined manifest | `results/<run>/manifest.csv` |
| `preview` | contact sheet per unit | `results/<run>/stimuli_preview.png` |
| `train-counter` | fine-tunes the count-trained ResNet-18 (random arrays only) | `data/models/resnet18_count.pt` |
| `extract` | layer activations for every model (+ CLIP zero-shot answers) | `results/<run>/features/*.npz` |
| `vlm` | generative VLM answers, plain vs count-by-groups prompt | `results/<run>/vlm_<model>.csv` |
| `analyze` | all analyses, figures, report | `results/<run>/*.csv`, `figures/`, `report.md` |

## Stimuli

Each image belongs to a **unit** = `format/condition`, e.g. `set/dots_area_grid`.

| condition | arrangement | notes |
|---|---|---|
| `<item>_random` | uniform scatter | counts 1–30 |
| `<item>_groups` | *N/g* compact clusters of *g* (pairs, triangles, squares, pentagons, hexagons), *g* ∈ 2–6 | `group_size`, `n_groups` columns |
| `<item>_grid` | most-square *r × c* lattice | primes and very elongated grids are skipped |
| `<item>_factorial` | totals {12, 18, 24} × group sizes {2, 3, 6} | for the unit-level total vs group-size analysis |

`item` is `dots_area` (black dots, equal total area across counts) or `clipart` (coloured
icons). **Item size depends only on the count, never on the arrangement**, so total area is matched
across arrangements. Hull area, density and nearest-neighbour spacing (`nn_dist`) differ by
arrangement; they are recorded per image and used in the confound analysis. Tests check that every
dot is separable (no merged items) at every count × arrangement.

**Real photos** (toggle under `datasets:`): CountBenchQA and PixMo-Count are automatic. COCO is
automatic but large. FSC-147 (counts 7–30), MinneApple and your own photos need a manual download.
For PixMo, `test`/`validation` have human-verified counts but no point labels; `train` has point
labels (hull/density cues) but its counts are not verified. MNIST/SVHN digits and the classroom
scenes from an earlier design are still available but off.

## Models

| key | family | notes |
|---|---|---|
| `alexnet`, `vgg19`, `resnet18`, `resnet50` | CNN | ImageNet |
| `resnet18_count` | CNN, count-trained | ImageNet ResNet-18 fine-tuned to classify 1–30 on random arrays only (`train_counter:`) |
| `vit_b_16` / `dinov2_small` | ViT / self-supervised ViT | |
| `clip_vit_b32` (`_b16`, `_l14`) | multimodal | vision + text encoder; zero-shot counting |
| `vlm.models` | generative VLM | any HF image-text-to-text model (default Qwen2-VL-2B); behaviour only |

Add `untrained: true` to any registry model for a random-weights baseline.

## Analyses → output tables

| file | question | key columns |
|---|---|---|
| `grouping_weber.csv` | does structure sharpen representations? | `weber_w` per arrangement from pairwise discrimination of nearby counts (lower = sharper), matched counts only; `w_at_bound` = fit hit the search limit (near-perfect or chance), so read `mean_pair_acc` instead |
| `grouping_transfer.csv` | does structure bias estimates? | `log_bias`, `exact_acc` of a readout trained on random arrays |
| `grouping_units.csv` | do units code total or group size? | `frac_total`, `frac_group_size`, `frac_interaction` (per-unit ANOVA), `decode_*_acc`, `rho_n_groups`, `total_transfer_across_group_size` |
| `vlm.csv` | does "count by groups" prompting help? | accuracy by model × arrangement × prompt |
| `zeroshot_arrangement.csv` | CLIP prompt-counting by arrangement | `exact_acc`, `log_bias` |
| `effects.csv` | number line per architecture | distance/size/ratio effects, MDS line, `mnl_out_of_place` (the "2"), for `range` = `1-9` and `all` |
| `crossformat.csv` | same number structure across arrangements / photos? | `rsa_rho`/`rsa_p`, `decode_rho`/`decode_p` |
| `confounds.csv` | number or area / hull / density / spacing? | `partial_number`, `partial_<cue>` |
| `probes.csv` | readout accuracy per unit | `exact_acc`, `mae`, `tol2_acc`, `weber_w` |
| `behavior_link.csv` | internal structure vs behaviour | Spearman across layers × units |

**Read the p-values, not just the raw values, for cross-unit alignment.** A unit whose
activations vary mostly along one axis that happens to correlate with *n* makes raw
`decode_rho` and `cross_dist_rho` look large even for unrelated codes. The permutation p-values
(`*_p`) control for this. `mnl_align` is descriptive only.

## Layout

```
numsense/
  stimuli/    primitives, arrange (random/groups/grid), sets, cues, build (+ symbols, scenes: optional)
  datasets/   countbench, pixmo, coco, fsc147, minneapple, digits, folder
  models/     registry, extract, train (count-trained CNN), vlm (generative prompting)
  analysis/   core (effects, MDS), grouping, crossformat, confounds, probes, run, report
configs/      default.yaml (full), smoke.yaml (quick check)
tests/        stimulus correctness (exact counts, matched area, visible grouping) + analysis checks
```

```bash
.venv/Scripts/python -m pytest -q
```
