# numsense: does a pretrained ResNet-50 group like people do?

Code for the HML project. Core question: does a frozen, ImageNet-pretrained ResNet-50 decode number more
precisely from grouped arrays than from matched random ones, and does that hold for real photos? The
design and hypotheses (H1, H1b, H2, H3) are in [PROPOSAL.md](PROPOSAL.md). To run it on the cluster, see
[PACE.md](PACE.md).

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
.venv/Scripts/python -m numsense all -c configs/smoke.yaml --seed 0     # quick check; repeat for seeds 1, 2
.venv/Scripts/python -m numsense aggregate -c configs/smoke.yaml

.venv/Scripts/python -m numsense all -c configs/default.yaml --seed 0   # H1, H1b, H2: seeds 0-9
.venv/Scripts/python -m numsense all -c configs/photos.yaml             # H3
.venv/Scripts/python -m numsense aggregate -c configs/default.yaml      # tests, figures, summary.md
```

The model comparison runs one model at a time (`--model`, keys from `list-models`), so on PACE each model
is its own job. See [PACE.md](PACE.md), step 7.

```bash
.venv/Scripts/python -m numsense list-models -c configs/models.yaml
.venv/Scripts/python -m numsense extract -c configs/models.yaml --seed 0 --model dino_resnet50
.venv/Scripts/python -m numsense analyze -c configs/models.yaml --seed 0 --model dino_resnet50
```

`all` = `data` -> `extract` -> `analyze`. Each step caches its output; `--force` rebuilds it.

| config | what | results |
|---|---|---|
| `default.yaml` | core experiment, ten seeds | `results/core/seed<k>/`, then `results/core/` |
| `photos.yaml` | PixMo-Count, grouped vs scattered | `results/photos/` |
| `models.yaml`, `models_photos.yaml` | model comparison: the core design on 11 networks (exploratory) | `results/models/`, `results/models_photos/` |
| `smoke.yaml`, `smoke_photos.yaml` | small versions of `default` and `photos` | `results/smoke_*/` |
| `smoke_models.yaml`, `smoke_models_photos.yaml` | small model comparison (one model of each kind) | `results/smoke_models*/` |
| `extensions.yaml`, `smoke_extensions.yaml` | earlier, broader design (not core) | `results/main/`, `results/smoke/` |

## Core outputs

| file | content |
|---|---|
| `results/core/summary.md` | start here: verdicts, tables, figures |
| `results/core/hypotheses.csv` | estimate, 95% CI, p, Holm-corrected p, verdict |
| `results/core/weber_summary.csv` | mean *w* per model, item, layer, arrangement |
| `results/core/advantage.csv` | log(w_random / w_structured) per seed |
| `seed<k>/core_weber.csv` | `weber_w` (cue covariates in), `weber_w_raw` (out), `b_size`, `b_spacing` (cue reliance), `at_bound` |
| `seed<k>/core_groupcount.csv` | `r_group_count`, `r_total` (partial correlations) |
| `results/photos/core_photo_test.csv` | H3 permutation test |
| `results/models/models.csv` | model comparison: one row per model, every test with CI, p and Holm p across models |

`at_bound` means *w* hit the search limit (0.01 or 5). Near 5 the decoder is at chance, so read
`choice_acc` instead.

## Layout

```
numsense/
  stimuli/    matched (core layouts), arrange, sets, cues, build (+ symbols, scenes: optional)
  datasets/   pixmo + layout (core photos); countbench, coco, fsc147, minneapple, digits, folder (extensions)
  models/     registry, extract (+ train, vlm: extensions)
  analysis/   groupitizing, aggregate (core); run, report, core, grouping, crossformat, confounds, probes (extensions)
configs/      see the table above
pace/         Slurm scripts
tests/
```

```bash
.venv/Scripts/python -m pytest -q
```

# Extensions

Not part of the core experiment. Run with
`.venv/Scripts/python -m numsense all -c configs/extensions.yaml --keep-awake`. Commands used only here:
`train-counter` (fine-tunes the count-trained ResNet-18) and `vlm` (generative VLM prompts).

### Stimuli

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

### Models

| key | family | notes |
|---|---|---|
| `alexnet`, `vgg19`, `resnet18`, `resnet50` | CNN | ImageNet |
| `resnet18_count` | CNN, count-trained | ImageNet ResNet-18 fine-tuned to classify 1–30 on random arrays only (`train_counter:`) |
| `vit_b_16` / `dinov2_small` | ViT / self-supervised ViT | |
| `clip_vit_b32` (`_b16`, `_l14`) | multimodal | vision + text encoder; zero-shot counting |
| `vlm.models` | generative VLM | any HF image-text-to-text model (default Qwen2-VL-2B); behaviour only |

Add `untrained: true` to any registry model for a random-weights baseline.

### Analyses → output tables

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
