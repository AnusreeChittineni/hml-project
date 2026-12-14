# numsense: does a pretrained ResNet-50 group like people do?

Code, design, tests and results for the HML project, all in this file.

**Contents**

1. [Question](#1-question)
2. [Hypotheses](#2-hypotheses)
3. [Design](#3-design)
4. [How the results are tested](#4-how-the-results-are-tested)
5. [Model comparison (exploratory)](#5-model-comparison-exploratory)
6. [Results](#6-results)
7. [Limits](#7-limits)
8. [Setup and running locally](#8-setup-and-running-locally)
9. [Running on PACE](#9-running-on-pace)
10. [Outputs and code layout](#10-outputs-and-code-layout)
11. [Unit tests](#11-unit-tests)
12. [Extensions (earlier, broader proposal)](#12-extensions-earlier-broader-proposal)
13. [Developmental training, representation emergence, and OOD generalization](#13-developmental-training-representation-emergence-and-ood-generalization)

---

## 1. Question

People enumerate large sets faster and more precisely when the items form spatial groups
("groupitizing", Starkey & McCandliss 2014). Deep networks reproduce other signatures of human number
sense (Weber's law, ratio effects), but those are widely shared and do not show whether a network uses
spatial structure. **Can an ImageNet-pretrained ResNet-50 reproduce the groupitizing advantage, and does
it hold beyond dot arrays?**

## 2. Hypotheses

| | Alternative | Null | Test (`results/core/hypotheses.csv`) |
|---|---|---|---|
| **H1** grouping advantage | Weber fraction *w* lower for grouped than matched random arrays | no difference | log(w_random / w_groups) > 0, dots, pooled output |
| **H1b** spatial regularity | *w*: grid <= grouped < random | no difference across arrangements | grouped and grid both < random, and grid not reliably worse than grouped |
| **H2** layer-wise emergence | (a) group count is decodable deeper than total number; (b) the advantage grows from early to late layers | neither changes across layers | (a) mean decoding depth, group count minus total > 0; (b) slope of the advantage over layers > 0 |
| **H3** natural images | grouped object layouts beat scattered ones, as with dots | no advantage for natural images | log(w_scattered / w_grouped) > 0 on PixMo-Count photos; clip art is supporting evidence |

The five confirmatory tests (H1, H1b, H2a, H2b, H3) are one-sided and Holm-corrected together, on
ResNet-50 only. Everything else (other layers, clip art, the untrained network, robustness checks, other
models) is supporting, sensitivity or exploratory. Section 4 lists every test.

## 3. Design

**Generated images.** Counts 1-30, black dots and clip-art icons, 16 images per cell, in three
arrangements: random scatter, groups of 2-6, and square-ish grid (aspect ratio up to 2).

* *Matched across arrangements.* Image *i* at count *N* has the same item size, convex hull (within
  5%), icon type and background in every arrangement. If one arrangement cannot be placed, the draw is
  redrawn for all of them.
* *Varied apart from number.* Item and field size are jittered per image. They are drawn on the
  Size and Spacing axes of DeWind et al. (2015), which are independent of number by construction
  (item radius scales with (30/N)^0.25, hull area with N/30). Every count gets the same spread. All cues
  are measured and recorded.
* *Not matched.* Distance to the nearest neighbour. Proximity is what defines a group, so it cannot be
  equated. A grouping advantage may therefore be a local-spacing effect.

**Real photos.** PixMo-Count, counts 4-9, split by labelled object positions. *Grouped*: every object
belongs to a group of two or more, and the smallest gap between groups is at least 1.5 times the largest
link within a group (single-linkage merge heights). *Scattered*: no such grouping exists. Photos in
between are dropped. The two sets have equal numbers of photos per count, and equal numbers showing
people. 366 photos per layout survive the download.

**Model.** Frozen ImageNet ResNet-50 (torchvision `IMAGENET1K_V2` weights), no fine-tuning. Baseline:
the same network with random weights (a new initialisation per seed). Readouts: conv1, residual stages
1-4, pooled output. Feature maps are averaged to a 2x2 grid; with global pooling, stage 4 and the pooled
output would be identical.

**Decoding number.** For each stage and arrangement, at the counts all three arrangements share (4, 6,
8, 9, 12, 15, 16, 18, 20, 24, 25, 28, 30):

1. Ridge regression on log(number), five-fold cross-validated, ridge strength chosen by leave-one-out
   inside the training folds. Images that share a draw share a fold. Every arrangement trains on the
   same number of images. Standardised features are clipped at 5 SD: channels that are almost silent in
   training can otherwise spike on one held-out image and swamp its prediction.
2. Held-out images are compared in pairs of nearby counts (ratio up to 1.5): does the decoder rank them
   correctly?
3. *w* is fitted to those choices with a probit model,
   P(choose b) = Φ(b·d + b_size·Δlog Size/√2 + b_spacing·Δlog Spacing/√2), d = (n_b − n_a)/√(n_a² + n_b²),
   w = 1/b, bounded to [0.01, 5]. The Size and Spacing terms mean *w* reflects number rather than area,
   contour or density. The fit without them (`weber_w_raw`) is also reported.

**Group count.** Decoded from the same features on a set that crosses totals {12, 18, 24} with group
sizes {2, 3, 6}. Scores are partial correlations: group count with the total held constant, and the
reverse.

**Replication.** Ten seeds. Each has new stimuli, new cross-validation splits and a new untrained
network; tests are across seeds. The photo set is fixed, so H3 uses a permutation test (below).

**Compared with people.** Grouped and random Weber fractions from Maldonado Moscoso et al. (2020,
*Sci Rep* 10:14979, single task, Fig. 2 legend), 0.099 and 0.118, i.e. a log advantage of 0.176, are
printed next to the model's. Compare direction and rough size only: tasks and displays differ.

## 4. How the results are tested

### The pipeline, per seed

| step | command | what happens | output |
|---|---|---|---|
| 1. stimuli | `data` | render the matched arrays, record every cue | `data/stimuli/<run>/seed<k>/`, `manifest.csv` |
| 2. features | `extract` | run each frozen network, keep 6 readout layers (2x2 pooled) | `seed<k>/features/<model>.npz` |
| 3. decode | `analyze` | ridge decoder per layer x arrangement, pairwise choices, probit fit of *w*; group count vs total | `seed<k>/core_weber.csv`, `core_groupcount.csv` |
| 4. test | `aggregate` | combine seeds, run the hypothesis tests, draw figures | `hypotheses.csv`, `models.csv`, `summary.md`, `figures/` |

Photos go through steps 1-3 once (no seeds); step 3 also runs the permutation test.

### The statistics

* **Unit of analysis: the seed.** Each seed gives one value per measure (e.g. one grouping advantage).
  Tests are one-sample t-tests of those 10 values against 0, one-sided in the predicted direction, with a
  95% t confidence interval. `p_opposite` is the same test in the other direction; a confirmatory result
  with `p_opposite` < 0.05 is labelled "opposite direction".
* **Grouping advantage** = log(w_random / w_structured). 0 means no effect, > 0 means the structured
  arrays are judged more precisely. Log ratios do not depend on overall difficulty, so dots and clip art
  can be compared.
* **Decoding depth** (H2a) = the mean layer index weighted by how well a quantity decodes there
  (negative scores count as 0). Group count minus total > 0 means group count sits deeper.
* **Rise over layers** (H2b) = the slope of a straight line through the advantage at each layer, per
  seed.
* **Photos (H3)**: one fixed set, so a permutation test. The grouped / scattered labels are shuffled 1000
  times within count x (people or not), both decoders are refitted each time, and p = share of shuffles
  with an advantage at least as large as the real one.
* **Two tiers of correction.** Confirmatory: Holm over the 5 tests on ResNet-50. Exploratory (other
  models): Holm across the pretrained models, separately for each test (section 5). Supporting and
  sensitivity rows are not corrected.
* **Seeds at the bound.** If *w* hits 5, the decoder is at chance and an advantage computed from it means
  little; `seeds_at_bound` / `at_bound` flag this.

### Every row of `hypotheses.csv`

| hypothesis | role | test | what it tells you |
|---|---|---|---|
| H1 | confirmatory | dots, pooled output: log(w_random / w_groups) > 0 | the main effect |
| H1b | confirmatory | grouped AND grid < random (the weaker of the two is shown) | both kinds of structure help |
| H1b | ordering | log(w_groups / w_grid) | H1b fails if this is reliably < 0 (grid worse than groups) |
| H2a | confirmatory | decoding depth, group count minus total (layers) > 0 | group count represented deeper |
| H2a | sensitivity | the same without the first layer | conv1 cannot see groups at all, which alone shifts the centre |
| H2a | supporting | the same on the untrained network | is the depth effect learned or architectural? |
| H2a | supporting | pretrained minus untrained depth difference > 0 | learned part of the depth effect |
| H2b | confirmatory | slope of the advantage over layers > 0 | the advantage emerges late |
| H3 | confirmatory | photos: log(w_scattered / w_grouped) > 0, permutation test | carries over to real objects |
| H3 | supporting | clip art: log(w_random / w_groups) > 0 | carries over to non-dot items |
| baseline | supporting | untrained network: advantage > 0 | does the architecture alone produce it? |
| baseline | supporting | pretrained minus untrained advantage > 0 | does training produce it? |
| H1 | sensitivity | H1 without the Size and Spacing covariates | does the result depend on the cue control? |

### Every column of `weber_summary.csv` (and the per-seed `core_weber.csv`)

| column | meaning |
|---|---|
| `weber_w` / `w_mean` | Weber fraction with cue covariates (lower = more precise) |
| `weber_w_raw` | without cue covariates |
| `choice_acc` | share of held-out pairs ranked correctly (0.5 = chance) |
| `decode_r` | correlation of decoded and true log number |
| `b_size`, `b_spacing` | how much the choices follow Size and Spacing instead of number (0 = not at all) |
| `at_bound` / `seeds_at_bound` | *w* hit 0.01 or 5 |

## 5. Model comparison (exploratory)

ResNet-50 says ImageNet training produces the advantage, late in the network. To ask which part of
training does it, the same design runs across 11 pretrained networks (`configs/models.yaml`) plus 2
from-scratch numerosity-trained ResNet-50 conditions (`configs/models_numerosity.yaml`, combined via
`configs/models_combined.yaml`):

| group | models | question |
|---|---|---|
| ResNet-50, training | ImageNet labels (primary), DINO (self-supervised, no labels), CLIP (image-caption pairs), Stylized-ImageNet (shape-biased), Numerosity (mixed), Numerosity (random-only) | labels, language, shape bias, or direct numerosity training? |
| ResNet depth | ResNet-18, ResNet-101 | does depth help? |
| Classic CNNs | AlexNet, VGG-19 | the networks of earlier number-sense work |
| Transformers | ViT-B/16, DINOv2 ViT-B/14, CLIP ViT-B/16 | does global attention change when it appears? |

* The confirmatory tests stay on ResNet-50 alone. Every other model is exploratory.
* Each architecture has an untrained baseline (ResNet-18/50/101, AlexNet, VGG-19, ViT-B/16): 17
  networks in `configs/models.yaml` plus the 2 numerosity-trained ResNet-50 models (19 networks in all).
  DINO, CLIP, Stylized, Numerosity (mixed), and Numerosity (random-only) ResNet-50 share the untrained
  ResNet-50 baseline; DINOv2 and CLIP ViT share the untrained ViT-B/16. CLIP's ResNet-50 has a slightly
  different stem and attention pooling, so its baseline is approximate.
* Numerosity (mixed) and Numerosity (random-only) were trained from scratch on counts 1–16 for 30 epochs
  using `configs/developmental.yaml`, then evaluated unmodified (epoch-30 checkpoints, no retraining)
  through the exact `configs/models.yaml` `1–30` dots and clip art protocol. Real photos (`models_photos`)
  were not evaluated for these two models and are marked `not evaluated`.
* Six readouts per model, from the first stage to the final pooled vector; H1 is tested at the last
  (AlexNet: conv1-5 and fc7; VGG-19: the 5 pooling stages and fc7; ViTs: patch embedding, blocks 3, 6,
  9, 12 and the final pooled vector). Models differ in depth, so layer effects are compared on
  relative depth (0 = first readout, 1 = last).
* Transformer blocks are read as the CLS token plus the patch tokens averaged to a 2x2 grid, matching the
  2x2 layout kept from the CNN feature maps.
* Weights: torchvision (ResNets, AlexNet, VGG, ViT), the authors' releases (DINO ResNet-50, Stylized
  ResNet-50), open_clip (CLIP ResNet-50), Hugging Face (DINOv2, CLIP ViT), and our developmental
  epoch-30 checkpoints (`data/models/developmental/`).

### Every column of `models.csv`

One row per network. Each test has `_estimate`, `_lo`, `_hi` (95% CI), `_p` and, for trained models,
`_p_holm` (Holm across the evaluated trained models—13 models on dots/clipart/depth/vs-untrained, 11 on
photos). Untrained rows are references and are not tested.

| prefix | test (one-sided, > 0) |
|---|---|
| `dots_` | grouping advantage at the model's last layer, dots |
| `clipart_` | the same, clip art |
| `vs_untrained_` | advantage minus that of its untrained baseline |
| `slope_` | rise of the advantage from the first to the last layer (per full network depth) |
| `h2a_` | decoding depth, group count minus total, in fractions of the network |
| `h2a_nofirst_` | the same without the first layer |
| `photo_estimate`, `photo_p` | photo advantage and its permutation p |

In `summary.md` the same table marks Holm p < 0.05 with `*`.

## 6. Results

Full numbers: `results/core/summary.md`, `results/models/summary.md`, and the combined 19-network tables in
[docs/model_comparison_results/summary.md](docs/model_comparison_results/summary.md) (`models.csv`, 10 seeds,
366 photos per layout, 1000 permutations). Separate developmental (1–16) and OOD generalization (18–30)
results live in [docs/developmental_results/summary.md](docs/developmental_results/summary.md). Figures here
are in `docs/figures/`.

### Confirmatory (ResNet-50)

| | estimate (95% CI) | Holm p | verdict |
|---|---|---|---|
| H1: grouped more precise than random | 0.114 (0.060, 0.168) | 0.002 | supported |
| H1b: grid ≈ grouped < random | grid − groups = 0.007, n.s. | 0.002 | supported |
| H2a: group count decoded deeper than total | 0.29 layers | < 0.001 | formally supported, but architectural (below) |
| H2b: advantage grows over layers | +0.032 per layer | 0.002 | supported |
| H3: photos | −0.41 (permutation p = 0.91) | 0.91 | not supported; scattered photos are easier |

* **H1.** *w* at the pooled output: random 0.122, grouped 0.109, grid 0.108. That is an advantage of
  0.114 against 0.176 for people: about two-thirds of the human effect. Without the cue covariates it is
  the same (0.115), so Size and Spacing do not drive it.
* **H2b, and the role of training.** The advantage is negative at stages 1-3 (grouping hurts there) and
  turns positive only at stage 4 and the pooled output. The untrained network stays negative (−0.26) at
  every layer; pretrained minus untrained = +0.37 (p < 0.001).
* **H2a.** Almost all of the 0.29-layer difference comes from conv1, where group count decodes poorly
  (r ≈ 0.2) and the total better (r ≈ 0.65). Without conv1 it shrinks to 0.05 layers. The untrained
  network shows the same effect (0.32), and pretrained minus untrained is −0.04 (p = 0.996). So group
  count does sit deeper, but this comes from the architecture, not from training.
* **H3.** Scattered photos are decoded more precisely than grouped ones (*w* 0.48 vs 0.76). Clip art also
  shows no advantage (−0.08). A likely confound: in grouped photos objects overlap and occlude each other
  more; overlap was not controlled.

![Grouping advantage by layer](docs/figures/grouping_advantage_by_layer.png)
![Weber fraction by layer and arrangement](docs/figures/weber_by_layer.png)
![Group count vs total decoding](docs/figures/group_count_vs_total.png)

### Model comparison (exploratory)

Dots advantage at each model's last layer (people: 0.176; `*` = Holm p < 0.05 across the 13 trained
models evaluated on dots/clipart/depth, and 11 pretrained models evaluated on photos;
[docs/model_comparison_results/models.csv](docs/model_comparison_results/models.csv)):

| model | dots | vs untrained | rise over layers | clip art | photos (p) |
|---|---|---|---|---|---|
| **ResNet-50, ImageNet labels** | **0.112*** | 0.378* | 0.159* | −0.084 | −0.414 (0.911) |
| ResNet-50 CLIP (captions) | 0.040 | 0.306* | −0.017 | −0.165 | −0.616 (0.956) |
| VGG-19 | 0.040 | 0.404* | 0.089 | −0.137 | −0.135 (0.664) |
| ResNet-18 | 0.019 | 0.281* | −0.014 | −0.233 | −0.498 (0.851) |
| ResNet-101 | −0.014 | 0.353* | 0.008 | −0.150 | −0.288 (0.823) |
| AlexNet | −0.115 | 0.330* | 0.040 | −0.185 | −0.215 (0.715) |
| CLIP ViT-B/16 (captions) | −0.125 | 0.011 | 0.355* | −0.150 | −0.473 (0.934) |
| ResNet-50 DINO (no labels) | −0.150 | 0.116 | −0.170 | −0.232 | −0.552 (0.991) |
| ResNet-50 Stylized-ImageNet | −0.151 | 0.115* | −0.123 | −0.112 | −0.746 (0.959) |
| ViT-B/16 (ImageNet labels) | −0.320 | −0.184 | −0.260 | −0.187 | −0.556 (0.906) |
| DINOv2 ViT-B/14 (no labels) | −0.341 | −0.205 | −0.369 | −0.189 | −0.249 (0.703) |
| ResNet-50 Numerosity (mixed) | −0.462 | −0.196 | −0.421 | −0.125 | not evaluated |
| ResNet-50 Numerosity (random-only) | −0.547 | −0.281 | −0.586 | −0.101 | not evaluated |
| *untrained CNNs* | −0.26 to −0.45 | | | | |
| *untrained ViT-B/16* | −0.136 | | | | |

1. **Only label-supervised ResNet-50 shows a reliable advantage.** CLIP ResNet-50 and VGG-19 are slightly
   positive but not significant after correction; the rest—including both numerosity-trained ResNet-50
   conditions—are at or below 0.
2. **ImageNet training helps every CNN, whereas direct numerosity training does not produce a grouping advantage.**
   Every untrained CNN is hurt by grouping (−0.26 to −0.45); ImageNet/CLIP/DINO/SIN training raises all 8
   CNNs by 0.12–0.40, though only ImageNet-labeled ResNet-50 ends clearly above 0. In contrast, training
   ResNet-50 from scratch on dot numerosity substantially sharpened dot discrimination precision across every
   arrangement at `avgpool` (random *w* 0.032 mixed / 0.034 random-only, grid *w* 0.039 / 0.042, grouped *w*
   0.051 / 0.059, vs. 0.081–0.106 untrained and 0.108–0.122 ImageNet, `decode_r` >= 0.993), but improved random
   arrays even more than grouped arrays, leaving the grouping advantage negative (−0.462 mixed, −0.547
   random-only) and decreasing across layers (slope −0.421, −0.586).
3. **The training objective matters.** On the same ResNet-50 architecture: ImageNet labels +0.112*,
   captions +0.040, no labels (DINO) −0.150, shape bias (Stylized-ImageNet) −0.151, from-scratch
   numerosity regression −0.462 (mixed) and −0.547 (random-only). Note that under the expanded 13-model
   Holm correction, DINO's `vs_untrained` difference (+0.116, raw *p* = 0.0086) has Holm *p* = 0.052
   (compared to 0.035 in the original 11-model subset).
4. **Transformers go the other way.** Pretrained ViT and DINOv2 are worse than the untrained ViT. CLIP ViT
   starts very negative at the patch embedding and climbs steadily, but ends below 0.
5. **CNNs share one depth profile for natural-image models, while numerosity-trained ResNet-50 diverges late.**
   ImageNet-style CNNs sit near 0 at the first layer, dip mid-network, and recover late (only ImageNet
   ResNet-50 recovers above 0); numerosity-trained ResNet-50 models decline steadily from `conv1` toward
   `avgpool` on this metric because random-array precision outpaces grouped-array precision in late layers.
6. **The H2a depth effect is positive in all 19 networks** (0.004–0.070 of network depth), and the
   untrained ones show values as large as the trained ones (0.031–0.068). It is architectural.
7. **No network shows a grouping advantage for clip art or photos.** Numerosity-trained models also improve
   clip art precision (*w* 0.155–0.213 vs. 0.274–0.333 untrained) without yielding a grouping advantage
   (−0.125 mixed, −0.101 random-only).

![Model comparison across 13 trained models and untrained baselines (dots and clip art, last layer)](docs/figures/model_comparison.png)
![Grouping advantage over relative depth across all model groups including numerosity-trained ResNet-50](docs/figures/advantage_by_depth_models.png)

**In one paragraph.** A frozen, ImageNet-supervised ResNet-50 shows a groupitizing advantage for dot
arrays, about two-thirds of the human effect, emerging only in late layers and absent before training.
Across 13 trained networks, ImageNet/caption/self-supervised training reduces the grouping penalty seen in
untrained CNNs (with only label-supervised ResNet-50 ending reliably positive), whereas training ResNet-50
from scratch directly on dot numerosity (1–16) sharply improves overall dot precision without producing a
human-like grouping advantage on either dots (−0.462 mixed, −0.547 random-only) or clip art (−0.125, −0.101).
No network shows a grouping advantage for clip art or natural photos, and group count decodes deeper than
total count across all 19 networks regardless of training.

## 7. Limits

* Better decoding of grouped arrays does not prove a human-like counting mechanism. A linear decoder
  measures what is *decodable*, not what the network uses.
* Not every cue can be controlled at once (see *Not matched* in section 3).
* At a fixed total, group count and group size determine each other, so H2a cannot tell them apart.
* Earlier stages have fewer features than later ones. The untrained network has the same sizes, so
  compare against it before reading a depth effect as learned.
* The seeds vary stimuli, not pretrained networks: the claims are about these particular networks.
* Photo counts come from PixMo's training split and are not human-verified. Only spacing, not object
  size, is available as a covariate there, and object overlap is not controlled.
* The human value comes from a different task, display and count range (5-17).
* Everything in section 5 is exploratory.

## 8. Setup and running locally

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows (macOS/Linux: .venv/bin/python)
```

If pip or downloads fail with `CERTIFICATE_VERIFY_FAILED` (corporate or campus proxy), add
`--use-feature=truststore` to the pip command. The package itself loads `truststore` so that HF and
torchvision downloads use the OS certificate store.

```bash
.venv/Scripts/python -m numsense all -c configs/smoke.yaml --seed 0     # quick check; repeat for seeds 1, 2
.venv/Scripts/python -m numsense aggregate -c configs/smoke.yaml

.venv/Scripts/python -m numsense all -c configs/default.yaml --seed 0   # H1, H1b, H2: seeds 0-9
.venv/Scripts/python -m numsense all -c configs/photos.yaml             # H3
.venv/Scripts/python -m numsense aggregate -c configs/default.yaml      # tests, figures, summary.md
```

`all` = `data` -> `extract` -> `analyze`. Each step caches its output; `--force` rebuilds it.

The model comparison runs one model at a time (`--model`, keys from `list-models`), so on PACE each model
is its own job:

```bash
.venv/Scripts/python -m numsense list-models -c configs/models.yaml
.venv/Scripts/python -m numsense extract -c configs/models.yaml --seed 0 --model dino_resnet50
.venv/Scripts/python -m numsense analyze -c configs/models.yaml --seed 0 --model dino_resnet50
```

| config | what | results |
|---|---|---|
| `default.yaml` | core experiment, ten seeds | `results/core/seed<k>/`, then `results/core/` |
| `photos.yaml` | PixMo-Count, grouped vs scattered | `results/photos/` |
| `models.yaml`, `models_photos.yaml` | model comparison: the core design on 11 networks | `results/models/`, `results/models_photos/` |
| `smoke.yaml`, `smoke_photos.yaml` | small versions of `default` and `photos` | `results/smoke_*/` |
| `smoke_models.yaml`, `smoke_models_photos.yaml` | small model comparison (one model of each kind) | `results/smoke_models*/` |
| `extensions.yaml`, `smoke_extensions.yaml` | earlier, broader design (section 12) | `results/main/`, `results/smoke/` |

## 9. Running on PACE

Works on ICE and Phoenix. `<gtid>` is your GT username. Connect to the GT VPN first.

### 9.1 Get the code onto scratch

The repo, environment, caches and results all live in one folder, so put it on scratch (home is small).
Copy the zip from your machine with scp (Windows PowerShell, from the repo folder). Use the zip rather
than the folder: it leaves out `.venv`, `data/` and `results/`, which are Windows- or machine-specific and
are rebuilt on PACE.

```powershell
scp hml-project.zip <gtid>@login-ice.pace.gatech.edu:scratch/
ssh <gtid>@login-ice.pace.gatech.edu
```

Then on PACE:

```bash
cd ~/scratch
unzip -o hml-project.zip && cd hml-project
```

To send changes later, copy single files (`scp numsense/stimuli/build.py <gtid>@login-ice.pace.gatech.edu:scratch/hml-project/numsense/stimuli/`)
or send a new zip and run `unzip -o` again. Your `.venv`, `.cache` and `results` on PACE are kept.
Or with git, once the code is pushed: `git clone <your repo URL> hml-project` in `~/scratch`.

Run every command below from `~/scratch/hml-project`.

### 9.2 Set up once (login node)

Creates `.venv` and downloads all model weights (about 3 GB) and about 1,300 PixMo photos, so the jobs
themselves need no internet. Safe to rerun.

```bash
bash pace/setup.sh
```

If `module load anaconda3` fails, run `module spider anaconda3` and pass a version:
`export PACE_PYTHON_MODULE=anaconda3/<version>`. Photo links are Flickr URLs; some are dead and are
dropped. The table it prints shows how many are left per count.

### 9.3 Phoenix only: account and queue

```bash
pace-quota                                  # lists your charge accounts
export SBATCH_ACCOUNT=<account> SBATCH_QOS=embers
```

`embers` is the free queue and can be preempted; `inferno` is charged. On ICE skip this, unless `sbatch`
says an account, partition or QOS is missing (then set `SBATCH_ACCOUNT`, `SBATCH_PARTITION`, `SBATCH_QOS`).

### 9.4 Core experiment

Try one seed first, then submit everything:

```bash
mkdir -p logs
sbatch --array=0 pace/core.sbatch
squeue -u $USER
tail -f logs/core_0_<jobid>.out             # ends with "[core] tables in results/core/seed0"
bash pace/submit_all.sh
```

| job | what | asks for |
|---|---|---|
| `numsense-core` | seeds 0-9 as an array (H1, H1b, H2) | 1 GPU, 8 CPUs, 3 h each |
| `numsense-photos` | photos and permutation test (H3) | 1 GPU, 8 CPUs, 6 h |
| `numsense-aggregate` | tests and figures, after both succeed | 2 CPUs, 20 min |

### 9.5 Model comparison

```bash
bash pace/submit_models.sh
```

| job | what | asks for |
|---|---|---|
| `numsense-models-prep` | stimuli for all seeds and the photo list (CPU), so parallel jobs never write the same files | 8 CPUs, 2 h |
| `numsense-models` | one array task per network (17), all 10 seeds each | 1 GPU, 8 CPUs, 12 h each |
| `numsense-models-photos` | one task per network, photos and permutation test | 1 GPU, 8 CPUs, 8 h each |
| `numsense-aggregate` | tests, `models.csv`, figures, after all succeed | 2 CPUs, 20 min |

`logs/models_<task>_<jobid>.out` starts with the model it runs. The cached features take about 25 GB on
scratch; check your space with `pace-quota` first, and delete `results/models/seed*/features` once the
summary looks right.

### 9.6 Get the results back

Pack everything except the cached features on PACE, then copy one file:

```bash
tar czf results_light.tgz --exclude='features' results/core results/photos results/models results/models_photos
```

On your machine (PowerShell, repo folder):

```powershell
scp <gtid>@login-ice.pace.gatech.edu:scratch/hml-project/results_light.tgz .
tar xzf results_light.tgz
```

Start with `results/core/summary.md` and `results/models/summary.md`.

### 9.7 If something fails

| problem | fix |
|---|---|
| A seed failed or was preempted | `sbatch --array=<seed> pace/core.sbatch`: finished steps are cached |
| A model failed | `sbatch --array=<task> --export=ALL,CONFIG=configs/models.yaml pace/models.sbatch`, then `sbatch --export=ALL,CONFIG=configs/models.yaml pace/aggregate.sbatch` |
| `aggregate` is stuck on `DependencyNeverSatisfied` | `scancel` it, rerun the failed job, then `sbatch pace/aggregate.sbatch` (with `--export=ALL,CONFIG=...` for the model run) |
| Long GPU queue | `sbatch --gres=none pace/core.sbatch`: it also runs on CPU, only slower |
| `weber_w` at its limit in many seeds | raise `per_cell` in `configs/default.yaml`, and say so in the report |

## 10. Outputs and code layout

| file | content |
|---|---|
| `results/<run>/summary.md` | start here: verdicts, tables, figures |
| `results/<run>/hypotheses.csv` | estimate, 95% CI, p, Holm p, verdict (section 4) |
| `results/<run>/weber_summary.csv` | mean *w* per model, item, layer, arrangement |
| `results/<run>/advantage.csv` | log(w_random / w_structured) per seed, model, layer |
| `results/models/models.csv` | one row per network, every test (section 5) |
| `docs/model_comparison_results/` | published 19-network combined tables (`models.csv`, `summary.md`, `weber_summary.csv`, `hypotheses.csv`, `advantage.csv`) |
| `docs/developmental_results/` | published 10-seed developmental (`1–16`) & OOD (`18–30`) tables, tidy CSV, and figures |
| `seed<k>/core_weber*.csv` | per seed and layer: `weber_w`, `weber_w_raw`, `choice_acc`, `decode_r`, `b_size`, `b_spacing`, `at_bound` |
| `seed<k>/core_groupcount*.csv` | `r_group_count`, `r_total` (partial correlations) |
| `results/photos/core_photo_test*.csv` | photo permutation test: `advantage`, `p_greater`, null 2.5-97.5% |

Files named `<table>__<model>.csv` come from per-model runs (`--model`); `aggregate` combines them.

```
numsense/
  stimuli/    matched (core layouts), arrange, sets, cues, build (+ symbols, scenes: optional)
  datasets/   pixmo + layout (core photos); countbench, coco, fsc147, minneapple, digits, folder (extensions)
  models/     registry (all networks), extract (+ train, vlm: extensions)
  analysis/   groupitizing (decoders, Weber fit, permutation test), aggregate (tests, figures, summary);
              run, report, core, grouping, crossformat, confounds, probes (extensions)
configs/      section 8
pace/         Slurm scripts (section 9)
tests/        section 11
docs/figures/ copies of the result figures shown in section 6
```

## 11. Unit tests

```bash
.venv/Scripts/python -m pytest -q          # 66 tests, under a minute
```

These check the code, not the hypotheses: each feeds in a case with a known answer.

| what | tests |
|---|---|
| **Stimuli** | every item is a separate blob at every count x arrangement; matched layouts keep item size and convex hull within 5% across random / groups / grid; jittered Size and Spacing are uncorrelated with number (\|r\| < 0.05) but do vary; grouped arrays have much smaller nearest-neighbour spacing than random ones; total dot area is controlled |
| **Decoder and Weber fit** | on synthetic features with known noise, *w* recovers the noise SD (0.1 and 0.2); when a size cue is mixed in, it is attributed to `b_size` and `weber_w_raw` is clearly worse than `weber_w`; with pure-noise features, choices are at chance and *w* is large; the ridge decoder matches scikit-learn's `RidgeCV` |
| **Group count** | when features carry only the total, the total decodes (r > 0.8) and group count does not (\|r\| < 0.3) |
| **Photo split** | `gap_score` finds two clear clusters, and rates a line of points or a lone outlier as not grouped |
| **Statistics** | Holm correction matches a worked example; the model comparison table recovers known advantages, compares each model with its own untrained baseline, and leaves untrained rows out of the correction |
| **Models** | transformer token pooling keeps the CLS token and averages patches to the right 2x2 cells; the primary layer falls back to a model's last layer |
| **Extensions** | number-line effects detect a log code; cross-format RSA tells shared from unrelated codes; unit tuning separates total from group size; probe metrics; scene variants share a layout |

End-to-end checks are the smoke configs (section 8): they run every step on a few hundred images, and
`smoke_models.yaml` covers one network of each loading route (torchvision, author weights, open_clip,
Hugging Face) with downloads switched off after `prefetch`.

---

## 12. Extensions (earlier, broader proposal)

Not part of the core experiment. Run with
`.venv/Scripts/python -m numsense all -c configs/extensions.yaml --keep-awake`. Commands used only here:
`train-counter` (fine-tunes the count-trained ResNet-18) and `vlm` (generative VLM prompts). Its
hypotheses are named E1-E6 to keep them apart from H1-H3. The most direct next steps from the core
experiment:

1. **Training on number**: the count-trained ResNet-18 (`train-counter`), or a network trained from
   scratch, against the frozen baseline.
2. **Prompting a generative VLM** to count by groups (`vlm`).
3. **More natural images**: CountBenchQA, COCO, FSC-147 loaders are in `numsense/datasets/`.

*Combined proposal: "Do machines use grouping or multiplication when items are arranged in
groups or grids, as people do?" + "Do CNNs, vision transformers and multimodal models represent
numbers the same way?"*

### Research question

When the **same stimuli** go through the **same pipeline**, do CNNs, vision transformers and
multimodal (language-supervised) models

1. represent number on a human-like, compressed number line (with the same glitches, such as the
   displaced "2"), and
2. exploit **structure**, so that the same count is represented more precisely when items are
   arranged in groups or a grid than when they are scattered at random, as human counting is?

Does a model's internal number structure predict its behavioural counting accuracy?

### Why combine them

The architecture proposal asks *whether* number representations differ across model families;
the grouping proposal gives a sharp, human-grounded manipulation that should *separate* them.
Families differ in exactly the inductive biases that matter for structure:

* CNNs pool local features hierarchically, so they may register clusters (Karami et al. found a
  dot-trained CNN attending to clusters).
* ViTs relate all patches globally from layer 1, so they may pick up regular grids.
* Language-supervised models (CLIP; generative VLMs) have seen "3 rows of 4" in captions and
  can be *prompted* to count by groups.

### Gap

* Upadhyay & Varma (2023) found distance/size/ratio effects and a compressed number line with a
  displaced "2" in ImageNet CNNs, but only tested CNNs, counts 1–9 and random arrangements.
* Testolin et al. (2025): multimodal models fail at counting behaviourally; their internal
  representations have not been compared with CNNs/ViTs on one pipeline.
* Human grouping/subitizing-of-groups is well documented, but counting models (CountGD, VLMs,
  nDNN) either detect items one by one or regress one number; nobody has tested whether any of
  them **benefit** from structure, or whether their units encode **group size** vs. **total**.

### Hypotheses

| | Hypothesis | Test (output) |
|---|---|---|
| E1 | Distance and ratio effects and a log-compressed number line appear in all families on random arrays; the displaced "2" is not CNN-specific. | `effects.csv` (range `1-9` and `all`) |
| E2 | Structure does **not** sharpen machine number representations: Weber fraction *w* for grouped/grid arrays ≈ *w* for random arrays (humans: lower *w* for grouped). | `grouping_weber.csv` |
| E3 | Structure **biases** machine estimates: a readout trained on random arrays under- or over-estimates grouped and grid arrays at the same count, following hull and density changes rather than number. | `grouping_transfer.csv`, `confounds.csv` |
| E4 | Top-layer units encode the **total** more than the **group size** in ImageNet models; a model trained to count shifts this further; CLIP may also encode group size / number of groups. | `grouping_units.csv` |
| E5 | Prompting a VLM to "count by groups" improves accuracy on grouped/grid arrays but not on random ones. | `vlm.csv` |
| E6 | Internal number structure (ratio effect, *w*) and behavioural counting accuracy dissociate across models and layers. | `behavior_link.csv`, `zeroshot.csv`, `vlm.csv` |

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
arrangement; they are recorded per image and used in the confound analysis.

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
| baselines | | untrained VGG19, ViT-B/16, CLIP (`untrained: true` on any registry model) |

### Analyses

1. **Number line per architecture** (Upadhyay & Varma; Shah et al.): mean representation per
   count → cosine similarity → distance / size / ratio effects; 1-D MDS line, log compression,
   numbers out of place. Computed for counts 1–9 and for the full 1–30 range, per arrangement.
2. **Structure → precision** (Halberda & Odic): for each arrangement, cross-validated pairwise
   discrimination of nearby counts (ratio ≤ 1.5) from the layer's representation; fit
   P(correct) = Φ(|n₁−n₂| / (w·√(n₁²+n₂²))) → a model Weber fraction *w* per arrangement.
3. **Structure → bias:** a linear readout of log *n* trained on random arrays and applied to
   grouped/grid arrays at the same counts: mean log(estimate/true), and exact accuracy.
4. **Units: total or group size?** (Zorzi & Testolin; Mistry et al.): on the factorial set,
   two-way ANOVA per unit (total × group size) → share of units selective for each; population
   decoding of total, group size and number of groups; cross-group-size transfer of the total
   decoder.
5. **Cue confounds:** partial RSA of number vs total area, hull area, density, item size, and
   nearest-neighbour distance (spacing).
6. **Behaviour:** linear-probe counting (exact, MAE, ±2 tolerance; Zhao et al.), CLIP zero-shot
   by arrangement, generative-VLM accuracy for plain vs "count by groups" prompts; correlation
   of internal effects with behaviour (E6).
7. **Generalisation:** cross-unit RSA between random, grouped, grid and natural-photo number
   structure.

### Output tables

| file | question | key columns |
|---|---|---|
| `grouping_weber.csv` | does structure sharpen representations? | `weber_w` per arrangement (lower = sharper), matched counts only; `w_at_bound` = fit hit the search limit, so read `mean_pair_acc` instead |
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

### Risks and scoping

* Grouped/grid arrays also change hull and density; analysis 5 and the matched-count design
  address this, but a "structure" effect could still be a spacing effect. Report both.
* The human comparison is from the literature unless a behavioural study is run. The same
  stimulus files can be used for a short online human task (same counts, 700 ms exposure).
* CPU-only runs are slow (hours). The VLM prompting step is optional, runs on a subset, and is
  much faster on a GPU.

---

## 13. Developmental training, representation emergence, and OOD generalization

This extension (`configs/developmental.yaml`, `configs/smoke_developmental.yaml`) addresses three gaps left by the frozen ImageNet baseline experiments:

1. **Training from scratch** (`numsense/models/train_scratch.py`): trains randomly initialized ResNet-50 (`weights=None`) on numerosity estimation over smaller counts (`1-16`).
2. **Developmental representation tracking** (`numsense/models/extract_dev.py`, `numsense/analysis/developmental.py`): tracks total numerosity, group count, group size, and the grouping advantage across training epochs (`0..final`) and network layers (`conv1..avgpool`).
3. **Out-of-distribution generalization** (`numsense/analysis/generalization.py`): evaluates both behavioral regression-head extrapolation and frozen ID-fitted representational decoder extrapolation to unseen larger counts (`18-30`).

### 13.1 Research motivation and hypotheses

Evaluating only a frozen ImageNet-pretrained ResNet-50 against an untrained network shows that ImageNet training induces a late-layer grouping advantage, but it cannot reveal *when* during numerosity learning total number, group count, group size, and grouping precision emerge, nor whether exposure to grouped arrays is necessary or whether learned representations extrapolate beyond the training range.

| Hypothesis | Role | Operational test |
|---|---|---|
| **D1** | Primary | Total numerosity decodability (`id_total_r` at `avgpool`) increases from Epoch 0 to final epoch in `scratch_mixed` |
| **D2** | Primary | Group-count partial correlation (`r_group_count_partial_total` at `avgpool`) increases from Epoch 0 to final epoch in `scratch_mixed` |
| **D3** | Primary | Grouping advantage (`adv_groups = log(w_random / w_groups)` at `avgpool`) increases from Epoch 0 to final epoch in `scratch_mixed` |
| **D4** | Primary | Grouping advantage rises across network layers (`slope > 0`) at the final epoch of `scratch_mixed` |
| **D5** | Primary | `scratch_mixed` and `scratch_random` differ in final `avgpool` grouping advantage (paired two-sided comparison) |
| **D6** | Primary | Behavioral OOD MAE (`18-30`, matched counts) beats the constant training-set mean baseline |
| **D7** | Primary | Representational OOD grouping advantage (`avgpool`, `18-30`) remains `> 0` for `scratch_mixed` |
| Supporting | Supporting / Exploratory | Random-only emergence, mixed vs ImageNet comparison, grid advantage, group-size decoding, cross-group-size transfer, and ID-vs-OOD paired advantage difference |

### 13.2 Dataset construction, splits, and leakage prevention

Datasets are generated per replicate seed by `numsense/stimuli/developmental.py` using the DeWind-style cue-jittered `dots` generator (`numsense/stimuli/matched.py`, `numsense/stimuli/sets.py`):

* **Independent splits with disjoint seeds and yokes:** `train_mixed`, `train_random`, `val`, `id_test`, `ood_test`, and `factorial` each use an independent split-specific RNG namespace (`dev/<seed>/<split>`), ensuring that matched appearance draws (`yoke_uid`) never leak across splits.
* **Training splits (`train_numbers`, default `1-16`):**
  * `train_mixed`: `train_per_count` images per count, balanced across valid arrangements (`random`, `groups`, `grid`) at each count and across valid group sizes within `groups`.
  * `train_random`: identical count budget per number, restricted to `random` arrays only (supporting control testing whether explicit exposure to grouped/grid layouts is required).
* **Evaluation splits:**
  * `val` (`1-16`, matched across arrangements): used exclusively for monitoring validation loss/MAE and selecting `best_val.pt`.
  * `id_test` (`1-16`, matched across arrangements): fixed held-out in-distribution evaluation set shared across all checkpoints and model conditions within a seed.
  * `ood_test` (`18-30`, matched across arrangements): fixed held-out out-of-distribution set excluded completely from training, validation, checkpoint selection, and decoder fitting.
  * `factorial` (`totals: [8, 12, 16]`, `group_sizes: [2, 4]`): orthogonal in-distribution crossed design for total vs. group-count vs. group-size analyses.
* **Group-size configuration note:** The project abstract specifies groups of up to five items, whereas `configs/default.yaml` uses `group_sizes: [2, 3, 4, 5, 6]`. To preserve compatibility with completed core results, `configs/default.yaml` is left unchanged; the developmental configs set `group_sizes: [2, 3, 4, 5]` and factorial `group_sizes: [2, 4]`, which keeps all factorial totals inside `1-16` while matching the abstract's group-size bound.
* **Recorded visual cues:** Item radius, total area, convex hull area, hull corners, density, total perimeter, mean nearest-neighbor distance (`nn_dist`), and DeWind `log_size` / `log_spacing` are recorded per image in `manifest.csv`. Local proximity (`nn_dist`) remains inherently tied to spatial grouping.
* **Leakage checks:** `verify_split_integrity` asserts disjoint `image_path`, `yoke_uid`, and `seed_tag` across all splits, and disjoint count ranges between `train`/`val`/`id_test` and `ood_test`.

### 13.3 Model architecture and training

* **Architecture:** `torchvision.models.resnet50(weights=None)` with `fc` replaced by `nn.Linear(2048, 1)` predicting unconstrained scalar log numerosity (`log n`). No pretrained weights are loaded.
* **Objective & evaluation:** Smooth L1 loss (`beta = 0.1`, configurable to MSE) in log space; predictions are exponentiated (`exp(pred_log)`) into count space without clamping to the training range.
* **Training & checkpointing:** AdamW (`lr = 5e-4`, `weight_decay = 1e-4`), cosine LR schedule, optional horizontal/vertical flips (count- and cue-preserving symmetries), and CUDA mixed precision when available.
* **Checkpoint schedule:** `epoch_0.pt` (exact random initialization prior to any gradient step), intermediate scheduled epochs (`[0, 1, 2, 5, 10, 15, 20, 30]` in `developmental.yaml`), `best_val.pt` (lowest `val_loss`), and `last.pt` (for `--resume`). Every checkpoint stores initialization seed, regime, epoch, split metadata, metrics, and a SHA256 `ckpt_hash` of parameter tensors.

### 13.4 Developmental representation analysis

Feature extraction (`numsense/models/extract_dev.py`) runs in `eval()` mode without gradients over the fixed `id_test`, `ood_test`, and `factorial` splits for every checkpoint and the frozen `ImageNet` ResNet-50 reference (`conv1, layer1, layer2, layer3, layer4, avgpool` with `pool = 2`). Cache signatures include `ckpt_hash`, checkpoint tag/epoch, layer configuration, and evaluation paths to prevent stale or cross-checkpoint reuse.

At every checkpoint and layer (`numsense/analysis/developmental.py`):

* **Total numerosity:** cross-validated ridge regression on `log(n)` (`yoke_folds`) over `id_test` (`id_total_r`, `id_total_r2`, `id_total_mae_log`, `id_total_mae_count`, `id_total_exact_acc`).
* **Factorial decoding:** on `factorial`, joint ridge decoding of `log(total)`, `log(n_groups)`, and `log(group_size)` with `log_size` and `log_spacing` covariates controlled via partial correlations (`r_total_partial_ngroups`, `r_total_partial_groupsize`, `r_group_count_partial_total`, `r_group_size_partial_total`), plus cross-factor generalization (`total_cross_gs_r`, `gs_cross_total_r`).
* **Identifiability limitation:** For equal-sized groups, `total = n_groups * group_size` (`log n = log k + log g`). These three quantities therefore have only two independent degrees of freedom: holding `total` constant makes `group_count` and `group_size` strictly inversely collinear. Decodability of all three quantities must not be interpreted as proof of three independent mechanisms.
* **Grouping advantage:** cue-adjusted Weber fractions `weber_w` and unadjusted `weber_w_raw` per arrangement (`random`, `groups`, `grid`) at matched ID counts (`[4, 6, 8, 9, 12, 15, 16]`), `adv_groups = log(w_random / w_groups)`, `adv_grid = log(w_random / w_grid)`, and bound flags (`at_bound` at `[0.01, 5.0]`).

### 13.5 Behavioral vs. representational OOD generalization

`numsense/analysis/generalization.py` separates two distinct forms of extrapolation to unseen counts (`18-30`):

1. **Behavioral generalization:** evaluates the from-scratch regression head directly on `id_test` and `ood_test` without retraining or recalibration, reporting MAE, RMSE, mean signed error (bias), relative error, exact rounded accuracy, correlation, and behavioral Weber fractions, benchmarked against constant baselines computed strictly from the training split (`baseline_train_mean`, `baseline_train_median`, `baseline_train_log_mean`).
2. **Representational generalization:** for each condition (Epoch 0, ImageNet, intermediate and final `scratch_mixed` / `scratch_random` checkpoints) and each layer, fits `RidgeDecoder` (`fit_ridge_decoder`: scaler, `Z_CLIP = 5`, LOO `alpha` selection, linear weights) strictly on ID counts (`id_test` matched counts), freezes the preprocessing and decoder, applies it to `ood_test` matched counts (`[18, 20, 24, 25, 28, 30]`), and estimates OOD Weber fractions (`weber_from_comparisons`) directly from those held-out predictions without refitting on OOD counts. Both precision (`weber_w`, `adv_groups`) and absolute error/bias (`mae`, `mean_signed_err`, `log_bias`) are reported so precision is never conflated with unbiased absolute extrapolation.

### 13.6 Statistical methodology and outputs

* **Unit of replication:** `seed` (independent stimulus draws, model initializations, and CV splits). Individual images, layers, and epochs within a seed are never treated as independent replicates.
* **Multiple-comparison control:** Primary hypotheses (`D1-D7`) are tested across seeds using one-sample/paired t-tests with 95% t-CIs and Holm correction together. Supporting and exploratory layer-by-epoch tests are uncorrected and labeled separately. Seeds `< 3` or saturated Weber fits (`at_bound`) are flagged explicitly.

Outputs in `results/<run_name>/`:

| File | Contents |
|---|---|
| `summary.md` | Verdicts, ID/OOD tables, bound flags, embedded figures |
| `hypotheses.csv` | Primary (`D1-D7`) and supporting/exploratory tests across seeds |
| `results_tidy.csv` | Long-format table (`condition, seed, checkpoint, epoch, layer, arrangement, count_range, metric, value`) |
| `training_log.csv`, `behavioral_summary.csv` | Training dynamics and behavioral ID/OOD metrics |
| `weber_summary.csv`, `dev_advantage.csv`, `dev_representations.csv` | Developmental Weber fractions, grouping advantages, and representation scores |
| `repr_ood_summary.csv`, `dev_repr_ood_advantage.csv` | Frozen-decoder OOD precision, bias, and grouping advantage |
| `figures/fig1_training_dynamics.png` | Loss, MAE, and exact accuracy vs. training epoch |
| `figures/fig2_representation_development.png` | Total numerosity, group count, and group size decoding across epochs |
| `figures/fig3_layer_by_epoch_heatmaps.png` | Layer-by-epoch heatmaps for total, group count, and group size |
| `figures/fig4_grouping_advantage_development.png` | Grouping advantage across layers and training epochs vs. Epoch 0 & ImageNet |
| `figures/fig5_numerosity_extrapolation.png` | Actual vs. predicted numerosity (`1-30`) by arrangement with train/OOD boundary |
| `figures/fig6_ood_performance.png` | OOD MAE, relative error, and Weber `w` across conditions and arrangements |
| `figures/fig7_id_vs_ood_grouping_advantage.png` | In-distribution vs. out-of-distribution grouping advantage across conditions and layers |

### 13.7 Running locally and on PACE

Smoke run (1 seed, small dataset — for pipeline verification only, not scientific inference):

```bash
.venv/Scripts/python -m numsense dev-all -c configs/smoke_developmental.yaml --seed 0
.venv/Scripts/python -m numsense dev-aggregate -c configs/smoke_developmental.yaml
```

Individual commands (resumable, cached):

```bash
.venv/Scripts/python -m numsense dev-data      -c configs/developmental.yaml --seed 0
.venv/Scripts/python -m numsense dev-train     -c configs/developmental.yaml --seed 0
.venv/Scripts/python -m numsense dev-extract   -c configs/developmental.yaml --seed 0
.venv/Scripts/python -m numsense dev-analyze   -c configs/developmental.yaml --seed 0
.venv/Scripts/python -m numsense dev-ood       -c configs/developmental.yaml --seed 0
.venv/Scripts/python -m numsense dev-aggregate -c configs/developmental.yaml
```

Full experiment on PACE (10 independent seed GPU jobs + aggregation):

```bash
python -m numsense prefetch -c configs/developmental.yaml   # once on login node if ResNet-50 weights are not yet cached
bash pace/submit_developmental.sh
```

Unit and integration tests (`tests/test_developmental.py`, `tests/test_generalization.py`, `tests/test_models_numerosity.py`):

```bash
.venv/Scripts/python -m pytest -q
```

### 13.8 Standardized integration into the Section 5–6 model comparison

The developmental experiment (`docs/developmental_results/`) evaluates models separately on ID (`1-16`) and unseen OOD (`18-30`) dot arrays with group sizes `2-5`, whereas the Section 5–6 model comparison (`configs/models.yaml`) evaluates all networks on `1-30` (`dots`, `clipart`, group sizes `2-6`). Because those count ranges and decoders differ (fitting a `1-30` ridge decoder is full-range readout, **not** strict OOD generalization), the already-trained epoch-30 checkpoints (`data/models/developmental/seed<k>/{mixed,random_only}/epoch_30.pt`) are evaluated through the exact `models.yaml` pipeline before combining them with the existing 17-network results.

* **Model registration & validation:** `resnet50_num_mixed` (`ResNet-50 Numerosity (mixed)`) and `resnet50_num_random` (`ResNet-50 Numerosity (random-only)`) in `numsense/models/registry.py` reconstruct `resnet50(weights=None)` with the single-output regression head, load `epoch_30.pt` strictly, verify `arch`, `pretrained=False`, `weights_init=random`, `seed`, `regime`, `epoch`, and SHA-256 `ckpt_hash`, and include `ckpt_hash` in feature-cache signatures (`numsense/models/extract.py`).
* **Configurations:**
  * `configs/models_numerosity.yaml`: identical stimulus/CV/Weber/layer settings to `configs/models.yaml`, reusing `data/stimuli/models/seed<k>/` read-only when present (or generating deterministic matched stimuli under `data/stimuli/models_numerosity/seed<k>/` while verifying zero overlap with `data/stimuli/developmental/`).
  * `configs/smoke_models_numerosity.yaml`: single-seed (`seed=0`) verification config for PACE smoke testing.
  * `configs/models_numerosity_photos.yaml`: optional PixMo-Count photo evaluation matching `configs/models_photos.yaml`; if not run, photos remain marked `not evaluated` (never zero-filled).
  * `configs/models_combined.yaml`: merges `results/models/` (unpacked automatically from `results_light.tgz` if needed) with `results/models_numerosity/` into `results/models_numerosity/combined/`, preserving confirmatory `H1-H3` tests on `resnet50`, recalculating exploratory Holm corrections across all evaluated trained models, and generating updated `model_comparison.png` and `advantage_by_depth_models.png` across all models in `ResNet-50, training`.
* **Result locations:**
  * Raw per-seed evaluation outputs: `results/models_numerosity/seed<k>/`
  * Combined tables & figures: `results/models_numerosity/combined/`
  * Published tables & figures (published from PACE via `publish-models`): `docs/model_comparison_results/` and `docs/figures/{model_comparison,advantage_by_depth_models}.png`

**PACE execution commands (`ice-gpu` A100):**

```bash
git pull origin feat/developmental-ood-training
bash pace/models_numerosity_preflight.sh                  # verify all 20 checkpoints & stimuli
sbatch pace/models_numerosity_smoke.sbatch                # 1-seed smoke check (seed 0)
bash pace/submit_models_numerosity.sh                     # prep -> 20-task array (0-19) -> combine & publish
bash pace/export_models_numerosity.sh                     # lightweight tgz without checkpoints/feature caches
```
