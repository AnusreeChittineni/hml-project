# NumSense: does a pretrained ResNet-50 show the human groupitizing advantage?

This file follows the project presentation. The earlier, broader proposal is kept at the end as
**Extensions**; its code still runs, but it is not part of the core experiment.

## Question

People enumerate large sets faster and more precisely when the items form spatial groups
("groupitizing", Starkey & McCandliss 2014). Deep networks reproduce other signatures of human number
sense (Weber's law, ratio effects), but those are widely shared and do not show whether a network uses
spatial structure. **Can an ImageNet-pretrained ResNet-50 reproduce the groupitizing advantage, and does
it hold beyond dot arrays?**

## Hypotheses

| | Alternative | Null | Test (`results/core/hypotheses.csv`) |
|---|---|---|---|
| **H1** grouping advantage | Weber fraction *w* lower for grouped than matched random arrays | no difference | log(w_random / w_groups) > 0, dots, pooled output |
| **H1b** spatial regularity | *w*: grid <= grouped < random | no difference across arrangements | grouped and grid both < random, and grid not reliably worse than grouped |
| **H2** layer-wise emergence | (a) group count is decodable deeper than total number; (b) the advantage grows from early to late layers | neither changes across layers | (a) mean decoding depth, group count minus total > 0; (b) slope of the advantage over layers > 0 |
| **H3** natural images | grouped object layouts beat scattered ones, as with dots | no advantage for natural images | log(w_scattered / w_grouped) > 0 on PixMo-Count photos; clip art is supporting evidence |

The five confirmatory tests (H1, H1b, H2a, H2b, H3) are one-sided and Holm-corrected together. All
other layers, the clip-art set and the untrained network are descriptive or supporting.

## Design

**Generated images.** Counts 1-30, black dots and clip-art icons, 16 images per cell, in three
arrangements: random scatter, groups of 2-6, and square-ish grid (aspect ratio up to 2).

* *Matched across arrangements.* Image *i* at count *N* has the same item size, convex hull (within
  5%), icon type and background in every arrangement.
* *Varied apart from number.* Item and field size are jittered per image. They are drawn on the
  Size and Spacing axes of DeWind et al. (2015), which are independent of number by construction. All
  cues are measured and recorded.
* *Not matched.* Distance to the nearest neighbour. Proximity is what defines a group, so it cannot be
  equated. A grouping advantage may therefore be a local-spacing effect.

**Real photos.** PixMo-Count, counts 4-9, split by labelled object positions. *Grouped*: every object
belongs to a group of two or more, and the smallest gap between groups is at least 1.5 times the largest
link within a group. *Scattered*: no such grouping exists. Photos in between are dropped. The two sets
have equal numbers of photos per count, and equal numbers showing people.

**Model.** Frozen ImageNet ResNet-50 (torchvision `IMAGENET1K_V2` weights), no fine-tuning. Baseline:
the same network with random weights. Readouts: conv1, residual stages 1-4, pooled output. Feature maps
are averaged to a 2x2 grid; with global pooling, stage 4 and the pooled output would be identical.

**Decoding number.** For each stage and arrangement, at the counts all three arrangements share (4, 6,
8, 9, 12, 15, 16, 18, 20, 24, 25, 28, 30):

1. Ridge regression on log(number), five-fold cross-validated. Images that share a draw share a fold.
   Every arrangement trains on the same number of images.
   Standardised features are clipped at 5 SD: channels that are almost silent in training can otherwise
   spike on one held-out image and swamp its prediction.
2. Held-out images are compared in pairs of nearby counts (ratio up to 1.5): does the decoder rank them
   correctly?
3. *w* is fitted to those choices, with differences in log Size and log Spacing as covariates, so *w*
   reflects number rather than area, contour or density. The fit without covariates is also reported.

**Group count.** Decoded from the same features on a set that crosses totals {12, 18, 24} with group
sizes {2, 3, 6}. Scores are partial correlations: group count with the total held constant, and the
reverse.

**Replication.** Ten seeds. Each has new stimuli, new cross-validation splits and a new untrained
network; tests are across seeds. The photo set is fixed, so H3 uses a permutation test that shuffles the
layout labels and refits both decoders.

## Compared with people

Grouped and random Weber fractions from Maldonado Moscoso et al. (2020, *Sci Rep* 10:14979), 0.099 and
0.118, are printed next to the model's. Compare direction and rough size only: tasks and displays differ.

## Model comparison (exploratory)

The ResNet-50 result says ImageNet training produces the advantage, late in the network. To ask which
part of training does it, the same design runs on 11 networks (`configs/models.yaml`):

| group | models | question |
|---|---|---|
| ResNet-50, training | ImageNet labels (primary), DINO (self-supervised, no labels), CLIP (image-caption pairs), Stylized-ImageNet (shape-biased) | labels, language, or shape bias? |
| ResNet depth | ResNet-18, ResNet-101 | does depth help? |
| Classic CNNs | AlexNet, VGG-19 | the networks of earlier number-sense work |
| Transformers | ViT-B/16, DINOv2 ViT-B/14, CLIP ViT-B/16 | does global attention change when it appears? |

* The confirmatory tests above stay on ResNet-50 alone. Every other model is exploratory: each test is
  Holm-corrected across the pretrained models, separately per test.
* Each architecture has an untrained baseline (ResNet-18/50/101, AlexNet, VGG-19, ViT-B/16). DINO, CLIP
  and Stylized ResNet-50 share the untrained ResNet-50; DINOv2 and CLIP ViT share the untrained ViT-B/16.
  CLIP's ResNet-50 has a slightly different stem and attention pooling, so its baseline is approximate.
* Six readouts per model, from the first stage to the final pooled vector; H1 is tested at the last. Since
  models differ in depth, layer effects (H2) are compared on relative depth (0 = first readout, 1 = last).
* Transformer blocks are read as the CLS token plus the patch tokens averaged to a 2x2 grid, matching the
  2x2 layout kept from the CNN feature maps.

## Limits

* Better decoding of grouped arrays does not prove a human-like counting mechanism.
* Not every cue can be controlled at once (see *Not matched*).
* At a fixed total, group count and group size determine each other, so H2a cannot tell them apart.
* Earlier stages have fewer features than later ones. The untrained network has the same sizes, so
  compare against it before reading a depth effect as learned.
* The seeds vary stimuli, not pretrained networks: the claims are about this ResNet-50.
* Photo counts come from PixMo's training split and are not human-verified. Only spacing, not object
  size, is available as a covariate there.

---

# Extensions

Everything below is the earlier proposal. Run it with `configs/extensions.yaml`. Its hypotheses are
renamed E1-E6 to keep them apart from H1-H3 above. The most direct next steps from the core experiment:

1. **Other architectures** on the core stimuli: add e.g. `{name: vit_b_16}` or `{name: clip_vit_b32}` to
   `models:` in `default.yaml`. The decoder works for any registry model; `aggregate` needs its tests
   pointed at the new model.
2. **Training on number**: the count-trained ResNet-18 (`train-counter`), or a network trained from
   scratch, against the frozen baseline.
3. **Prompting a generative VLM** to count by groups (`vlm`).
4. **More natural images**: CountBenchQA, COCO, FSC-147 loaders are in `numsense/datasets/`.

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

So "does structure help?" becomes a test of which architectures carry which biases, and the
grouping manipulation provides the behavioural accuracy contrast that the architecture
proposal's internal ↔ behaviour question needs.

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

### Design

**Stimuli** (synthetic, exact labels, all cues recorded)

* **Item type:** area-controlled dots · coloured clip-art icons (apples, blocks, balls, ...)
* **Count:** 1–30 (extended range; 1–9 subset for the classic number-line comparison)
* **Arrangement** at the same count:
  * `random`: uniform scatter
  * `groups`: *N/g* clusters of *g* items, *g* ∈ {2, 3, 4, 5, 6} (e.g. 12 = 4 groups of 3)
  * `grid`: regular *r × c* lattice, as square as possible (e.g. 12 = 3 × 4)
  * `factorial`: totals {12, 18, 24} × group sizes {2, 3, 6}, fully crossed, for the
    unit-level total vs. group-size analysis
* Item size is constant across arrangements at a given count, so total area is matched. Hull,
  density and nearest-neighbour distance change with arrangement; these are recorded and
  controlled statistically.

**Natural images:** CountBenchQA, PixMo-Count (+ optional COCO, FSC-147 for 7–30, own photos),
for the "dots through real photos" generalisation.

**Models**

| family | models |
|---|---|
| CNN | AlexNet, VGG19 (Upadhyay & Varma replication), ResNet-50 |
| CNN, count-trained (nDNN-like) | ResNet-18 fine-tuned to classify counts 1–30 on random arrays only |
| ViT | ViT-B/16 (supervised), DINOv2-S (self-supervised) |
| multimodal encoder | CLIP ViT-B/32 (vision + text, zero-shot counting) |
| generative VLM (behaviour only) | Qwen2-VL-2B (or any HF image-text-to-text model), "how many?" vs "count by groups" prompts |
| baselines | untrained VGG19, ViT-B/16, CLIP |

### Analyses

1. **Number line per architecture** (Upadhyay & Varma; Shah et al.): mean representation per
   count → cosine similarity → distance / size / ratio effects; 1-D MDS line, log compression,
   numbers out of place. Computed for counts 1–9 and for the full 1–30 range, per arrangement.
2. **Structure → precision** (Halberda & Odic): for each arrangement, cross-validated pairwise
   discrimination of nearby counts (ratio ≤ 1.5) from the layer's representation; fit
   P(correct) = Φ(|n₁−n₂| / (w·√(n₁²+n₂²))) → a model Weber fraction *w* per arrangement.
   Structure helps if *w*(groups/grid) < *w*(random), compared on the counts all arrangements share.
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
   structure (does the same number line hold across arrangements and into photos?).

### Risks and scoping

* Grouped/grid arrays also change hull and density; analysis 5 and the matched-count design
  address this, but a "structure" effect could still be a spacing effect. Report both.
* The human comparison is from the literature unless a behavioural study is run. The same
  stimulus files can be used for a short online human task (same counts, 700 ms exposure).
* CPU-only runs are slow (hours). The VLM prompting step is optional, runs on a subset, and is
  much faster on a GPU.
