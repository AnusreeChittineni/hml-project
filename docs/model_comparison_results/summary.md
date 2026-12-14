# Core results: `models_numerosity/combined`

10 of 10 replicates. Advantage = log(w_random / w_structured); > 0 means structure helps. Tests use `avgpool`; p-values are one-sided, Holm-corrected over the confirmatory tests.

## Hypotheses

| hypothesis | role | test | n | estimate | lo | hi | p | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|
| H1 | confirmatory | dots, avgpool: log(w_random / w_groups) > 0 | 10 | 0.1124 | 0.0576 | 0.1672 | 0.0006 | 0.0019 | supported |
| H1b | confirmatory | dots, avgpool: grouped AND grid < random (weaker of the two shown) | 10 | 0.1124 | 0.0576 | 0.1672 | 0.0006 | 0.0019 | supported |
| H1b | ordering | dots, avgpool: log(w_groups / w_grid); H1b fails if reliably < 0 | 10 | 0.0079 | -0.0386 | 0.0545 | 0.3543 |  |  |
| H2a | confirmatory | dots: mean decoding depth, group count minus total (layers) > 0 | 10 | 0.2860 | 0.2434 | 0.3285 | 0.0000 | 0.0000 | supported |
| H2a | sensitivity | dots: H2a without the first layer | 10 | 0.0494 | 0.0452 | 0.0536 | 0.0000 |  |  |
| H2a | supporting | untrained, dots: mean decoding depth, group count minus total > 0 | 10 | 0.3222 | 0.2791 | 0.3653 | 0.0000 |  |  |
| H2a | supporting | dots: decoding-depth difference, pretrained minus untrained > 0 | 10 | -0.0362 | -0.0601 | -0.0124 | 0.9963 |  |  |
| H2b | confirmatory | dots: slope of grouping advantage over layers > 0 | 10 | 0.0319 | 0.0169 | 0.0468 | 0.0005 | 0.0019 | supported |
| H3 | confirmatory | photos, avgpool: log(w_scattered / w_grouped) > 0, permutation test | 366 | -0.4139 |  |  | 0.9111 | 0.9111 | not supported |
| H3 | supporting | clip art, avgpool: log(w_random / w_groups) > 0 | 10 | -0.0837 | -0.1225 | -0.0450 | 0.9996 |  |  |
| baseline | supporting | untrained, dots, avgpool: log(w_random / w_groups) > 0 | 10 | -0.2659 | -0.3274 | -0.2044 | 1.0000 |  |  |
| baseline | supporting | dots, avgpool: advantage pretrained minus untrained > 0 | 10 | 0.3783 | 0.2951 | 0.4614 | 0.0000 |  |  |
| H1 | sensitivity | dots, avgpool: H1 without cue covariates | 10 | 0.1131 | 0.0603 | 0.1659 | 0.0005 |  |  |

## Weber fractions at `avgpool`

| model | item | arrangement | w_mean | w_sd | w_raw_mean | choice_acc | decode_r | b_size | b_spacing | seeds_at_bound |
|---|---|---|---|---|---|---|---|---|---|---|
| resnet50 | clipart | grid | 0.185 | 0.008 | 0.185 | 0.805 | 0.946 | 0.017 | 0.272 | 0 |
| resnet50 | clipart | groups | 0.228 | 0.012 | 0.228 | 0.759 | 0.932 | 0.173 | -0.034 | 0 |
| resnet50 | clipart | random | 0.210 | 0.017 | 0.210 | 0.779 | 0.936 | 0.021 | 0.232 | 0 |
| resnet50 | dots | grid | 0.108 | 0.006 | 0.110 | 0.894 | 0.982 | -0.234 | -0.866 | 0 |
| resnet50 | dots | groups | 0.109 | 0.005 | 0.111 | 0.891 | 0.982 | -0.068 | -1.023 | 0 |
| resnet50 | dots | random | 0.122 | 0.006 | 0.124 | 0.876 | 0.976 | -0.134 | -0.919 | 0 |
| resnet50__untrained | clipart | grid | 0.274 | 0.023 | 0.291 | 0.712 | 0.868 | 0.629 | 0.915 | 0 |
| resnet50__untrained | clipart | groups | 0.333 | 0.035 | 0.351 | 0.686 | 0.839 | 0.649 | 0.112 | 0 |
| resnet50__untrained | clipart | random | 0.296 | 0.035 | 0.312 | 0.702 | 0.855 | 0.615 | 0.601 | 0 |
| resnet50__untrained | dots | grid | 0.086 | 0.006 | 0.125 | 0.870 | 0.963 | 3.046 | 1.180 | 0 |
| resnet50__untrained | dots | groups | 0.106 | 0.008 | 0.152 | 0.843 | 0.953 | 3.022 | 0.512 | 0 |
| resnet50__untrained | dots | random | 0.081 | 0.007 | 0.127 | 0.869 | 0.959 | 3.481 | 0.899 | 0 |

## Compared with people

Human log advantage 0.176 (w 0.118 random, 0.099 grouped; Maldonado Moscoso et al. 2020, Sci Rep 10:14979 (single task, Fig. 2 legend)). Model, dots, `avgpool`: 0.112. Compare direction and relative size only: counts, task and display differ, and the human stimuli were not these images.

## Real photos (PixMo-Count)

| model | layer | arrangement | weber_w | weber_w_raw | choice_acc | decode_r | n_images | at_bound |
|---|---|---|---|---|---|---|---|---|
| resnet50 | conv1 | scattered | 5.000 | 5.000 | 0.500 | -0.042 | 366 | True |
| resnet50 | conv1 | grouped | 5.000 | 5.000 | 0.485 | -0.059 | 366 | True |
| resnet50 | layer1 | scattered | 1.082 | 1.345 | 0.551 | 0.101 | 366 | False |
| resnet50 | layer1 | grouped | 1.308 | 1.281 | 0.556 | 0.206 | 366 | False |
| resnet50 | layer2 | scattered | 0.540 | 0.605 | 0.612 | 0.298 | 366 | False |
| resnet50 | layer2 | grouped | 0.929 | 0.918 | 0.576 | 0.244 | 366 | False |
| resnet50 | layer3 | scattered | 0.429 | 0.451 | 0.648 | 0.411 | 366 | False |
| resnet50 | layer3 | grouped | 0.519 | 0.531 | 0.630 | 0.391 | 366 | False |
| resnet50 | layer4 | scattered | 0.475 | 0.496 | 0.636 | 0.379 | 366 | False |
| resnet50 | layer4 | grouped | 0.842 | 0.835 | 0.583 | 0.251 | 366 | False |
| resnet50 | avgpool | scattered | 0.483 | 0.508 | 0.631 | 0.361 | 366 | False |
| resnet50 | avgpool | grouped | 0.756 | 0.776 | 0.590 | 0.254 | 366 | False |
| resnet50__untrained | conv1 | scattered | 5.000 | 5.000 | 0.490 | -0.054 | 366 | True |
| resnet50__untrained | conv1 | grouped | 5.000 | 5.000 | 0.492 | -0.059 | 366 | True |
| resnet50__untrained | layer1 | scattered | 5.000 | 5.000 | 0.492 | -0.060 | 366 | True |
| resnet50__untrained | layer1 | grouped | 2.157 | 1.712 | 0.540 | 0.168 | 366 | False |
| resnet50__untrained | layer2 | scattered | 5.000 | 5.000 | 0.503 | -0.065 | 366 | True |
| resnet50__untrained | layer2 | grouped | 2.119 | 1.675 | 0.542 | 0.152 | 366 | False |
| resnet50__untrained | layer3 | scattered | 5.000 | 5.000 | 0.504 | -0.048 | 366 | True |
| resnet50__untrained | layer3 | grouped | 1.335 | 1.098 | 0.566 | 0.192 | 366 | False |
| resnet50__untrained | layer4 | scattered | 3.682 | 5.000 | 0.509 | -0.031 | 366 | False |
| resnet50__untrained | layer4 | grouped | 1.146 | 0.965 | 0.575 | 0.203 | 366 | False |
| resnet50__untrained | avgpool | scattered | 2.610 | 3.919 | 0.517 | 0.005 | 366 | False |
| resnet50__untrained | avgpool | grouped | 1.104 | 0.946 | 0.578 | 0.186 | 366 | False |

| model | layer | advantage | null_lo | null_hi | p_greater | permutations | n_per_layout |
|---|---|---|---|---|---|---|---|
| resnet50 | avgpool | -0.4139 | -0.5850 | 0.6689 | 0.9111 | 1000 | 366 |
| resnet50__untrained | avgpool | 0.6356 | -1.4322 | 1.5125 | 0.2717 | 1000 | 366 |

## Model comparison (exploratory)

Grouping advantage log(w_random / w_groups) at each model's last readout layer, mean over seeds; > 0 means grouping helps. People: 0.176. `*` = p < 0.05 one-sided after Holm correction across the trained models evaluated on each test, separately for each column (untrained rows are references, not tested; `n/a` / `not evaluated` = not tested on that stimulus set). Depth columns are in fractions of the network (0 = first readout layer, 1 = last), so models with different numbers of layers line up. Photos: permutation p. The confirmatory tests above use the bold model only; full numbers in `models.csv`.

| model | group | last layer | dots | 95% CI | clip art | vs untrained | rise over layers | H2a depth | H2a w/o first | photos (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| **ResNet-50 (ImageNet labels)** | ResNet-50, training | avgpool | 0.112* | [0.058, 0.167] | -0.084 | 0.378* | 0.159* | 0.057* | 0.010* | -0.414 (0.911) |
| ResNet-50 untrained |  | avgpool | -0.266 | [-0.327, -0.204] | -0.120 | n/a | -0.196 | 0.064 | 0.001 | 0.636 (0.272) |
| ResNet-50 DINO (no labels) | ResNet-50, training | avgpool | -0.150 | [-0.203, -0.097] | -0.232 | 0.116 | -0.170 | 0.038* | 0.006* | -0.552 (0.991) |
| ResNet-50 CLIP (captions) | ResNet-50, training | avgpool | 0.040 | [0.007, 0.072] | -0.165 | 0.306* | -0.017 | 0.027* | 0.009* | -0.616 (0.956) |
| ResNet-50 Stylized-ImageNet (shape) | ResNet-50, training | avgpool | -0.151 | [-0.174, -0.128] | -0.112 | 0.115* | -0.123 | 0.066* | 0.010* | -0.746 (0.959) |
| ResNet-50 Numerosity (mixed) | ResNet-50, training | avgpool | -0.462 | [-0.566, -0.357] | -0.125 | -0.196 | -0.421 | 0.061* | 0.003* | not evaluated |
| ResNet-50 Numerosity (random-only) | ResNet-50, training | avgpool | -0.547 | [-0.611, -0.482] | -0.101 | -0.281 | -0.586 | 0.063* | 0.003* | not evaluated |
| ResNet-18 | ResNet depth | avgpool | 0.019 | [-0.033, 0.070] | -0.233 | 0.281* | -0.014 | 0.070* | 0.008* | -0.498 (0.851) |
| ResNet-18 untrained |  | avgpool | -0.262 | [-0.342, -0.182] | -0.119 | n/a | -0.193 | 0.061 | -0.002 | 1.138 (0.095) |
| ResNet-101 | ResNet depth | avgpool | -0.014 | [-0.051, 0.023] | -0.150 | 0.353* | 0.008 | 0.054* | 0.011* | -0.288 (0.823) |
| ResNet-101 untrained |  | avgpool | -0.367 | [-0.423, -0.310] | -0.069 | n/a | -0.307 | 0.054 | -0.007 | -0.208 (0.838) |
| AlexNet | Classic CNNs | classifier.5 | -0.115 | [-0.148, -0.081] | -0.185 | 0.330* | 0.040 | 0.034* | 0.008* | -0.215 (0.715) |
| AlexNet untrained |  | classifier.5 | -0.445 | [-0.474, -0.415] | -0.408 | n/a | -0.220 | 0.031 | 0.012 | 0.046 (0.430) |
| VGG-19 | Classic CNNs | classifier.4 | 0.040 | [-0.024, 0.104] | -0.137 | 0.404* | 0.089 | 0.046* | 0.016* | -0.135 (0.664) |
| VGG-19 untrained |  | classifier.4 | -0.364 | [-0.416, -0.313] | -0.310 | n/a | -0.256 | 0.042 | 0.009 | -0.162 (0.751) |
| ViT-B/16 (ImageNet labels) | Transformers | encoder.ln | -0.320 | [-0.394, -0.246] | -0.187 | -0.184 | -0.260 | 0.020* | 0.003* | -0.556 (0.906) |
| ViT-B/16 untrained |  | encoder.ln | -0.136 | [-0.178, -0.094] | -0.013 | n/a | -0.106 | 0.068 | 0.010 | 0.584 (0.121) |
| DINOv2 ViT-B/14 (no labels) | Transformers | pooled | -0.341 | [-0.395, -0.286] | -0.189 | -0.205 | -0.369 | 0.011* | 0.008* | -0.249 (0.703) |
| CLIP ViT-B/16 (captions) | Transformers | embed | -0.125 | [-0.190, -0.060] | -0.150 | 0.011 | 0.355* | 0.004* | 0.008* | -0.473 (0.934) |

## Figures

![advantage_by_depth_models](../figures/advantage_by_depth_models.png)

![group_count_vs_total](../figures/group_count_vs_total.png)

![grouping_advantage_by_layer](../figures/grouping_advantage_by_layer.png)

![model_comparison](../figures/model_comparison.png)

![weber_by_layer](../figures/weber_by_layer.png)
