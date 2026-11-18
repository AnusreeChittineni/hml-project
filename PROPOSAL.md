# Do machines see structure in number? Grouping, grids and the number line across CNNs, ViTs and multimodal models

*Combined proposal: "Do machines use grouping or multiplication when items are arranged in
groups or grids, as people do?" + "Do CNNs, vision transformers and multimodal models represent
numbers the same way?"*

## Research question

When the **same stimuli** go through the **same pipeline**, do CNNs, vision transformers and
multimodal (language-supervised) models

1. represent number on a human-like, compressed number line (with the same glitches, such as the
   displaced "2"), and
2. exploit **structure**, so that the same count is represented more precisely when items are
   arranged in groups or a grid than when they are scattered at random, as human counting is?

Does a model's internal number structure predict its behavioural counting accuracy?

## Why combine them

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

## Gap

* Upadhyay & Varma (2023) found distance/size/ratio effects and a compressed number line with a
  displaced "2" in ImageNet CNNs, but only tested CNNs, counts 1–9 and random arrangements.
* Testolin et al. (2025): multimodal models fail at counting behaviourally; their internal
  representations have not been compared with CNNs/ViTs on one pipeline.
* Human grouping/subitizing-of-groups is well documented, but counting models (CountGD, VLMs,
  nDNN) either detect items one by one or regress one number; nobody has tested whether any of
  them **benefit** from structure, or whether their units encode **group size** vs. **total**.

## Hypotheses

| | Hypothesis | Test (output) |
|---|---|---|
| H1 | Distance and ratio effects and a log-compressed number line appear in all families on random arrays; the displaced "2" is not CNN-specific. | `effects.csv` (range `1-9` and `all`) |
| H2 | Structure does **not** sharpen machine number representations: Weber fraction *w* for grouped/grid arrays ≈ *w* for random arrays (humans: lower *w* for grouped). | `grouping_weber.csv` |
| H3 | Structure **biases** machine estimates: a readout trained on random arrays under- or over-estimates grouped and grid arrays at the same count, following hull and density changes rather than number. | `grouping_transfer.csv`, `confounds.csv` |
| H4 | Top-layer units encode the **total** more than the **group size** in ImageNet models; a model trained to count shifts this further; CLIP may also encode group size / number of groups. | `grouping_units.csv` |
| H5 | Prompting a VLM to "count by groups" improves accuracy on grouped/grid arrays but not on random ones. | `vlm.csv` |
| H6 | Internal number structure (ratio effect, *w*) and behavioural counting accuracy dissociate across models and layers. | `behavior_link.csv`, `zeroshot.csv`, `vlm.csv` |

## Design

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

## Analyses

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
   of internal effects with behaviour (H6).
7. **Generalisation:** cross-unit RSA between random, grouped, grid and natural-photo number
   structure (does the same number line hold across arrangements and into photos?).

## Risks and scoping

* Grouped/grid arrays also change hull and density; analysis 5 and the matched-count design
  address this, but a "structure" effect could still be a spacing effect. Report both.
* The human comparison is from the literature unless a behavioural study is run. The same
  stimulus files can be used for a short online human task (same counts, 700 ms exposure).
* CPU-only runs are slow (hours). The VLM prompting step is optional, runs on a subset, and is
  much faster on a GPU.
