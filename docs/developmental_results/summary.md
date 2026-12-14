# Developmental & OOD Generalization Results: `developmental`

Replicates found: **10 of 10** seeds. Training count range: `1..16` (in-distribution); unseen OOD count range: `18..30`.

## Hypothesis Tests (seed as replication unit)

| hypothesis | role | test | n | estimate | sd | lo | hi | p | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| D1_numerosity_learning | primary | scratch_mixed avgpool: id_total_r final minus epoch 0 > 0 | 10 | 0.0485 | 0.0060 | 0.0442 | 0.0528 | 0.0000 | 0.0000 | supported |
| D2_group_count_learning | primary | scratch_mixed avgpool: r_group_count_partial_total final minus epoch 0 > 0 | 10 | 0.0999 | 0.0601 | 0.0568 | 0.1429 | 0.0003 | 0.0013 | supported |
| D8_group_size_learning | supporting | scratch_mixed avgpool: r_group_size_partial_total final minus epoch 0 > 0 | 10 | 0.1137 | 0.0885 | 0.0503 | 0.1770 | 0.0014 |  |  |
| D9_total_cross_gs | supporting | scratch_mixed avgpool: total_cross_gs_r final minus epoch 0 > 0 | 10 | 0.1023 | 0.0280 | 0.0823 | 0.1223 | 0.0000 |  |  |
| D3_grouping_advantage_emergence | primary | scratch_mixed avgpool: adv_groups final minus epoch 0 > 0 | 10 | -0.0590 | 0.3215 | -0.2890 | 0.1710 | 0.7120 | 1.0000 | not supported |
| D4_late_layer_slope | primary | scratch_mixed final: slope of adv_groups over layers > 0 | 10 | -0.0617 | 0.0315 | -0.0843 | -0.0392 | 0.9999 | 1.0000 | opposite direction |
| D5_mixed_vs_random_advantage | primary | avgpool final: adv_groups scratch_mixed minus scratch_random != 0 | 10 | 0.2349 | 0.2269 | 0.0726 | 0.3972 | 0.0096 | 0.0385 | supported |
| D3c_random_only_emergence | supporting | scratch_random avgpool: adv_groups final minus epoch 0 > 0 | 10 | -0.2939 | 0.3080 | -0.5142 | -0.0735 | 0.9927 |  |  |
| D3d_random_only_final_gt0 | supporting | scratch_random avgpool final: adv_groups > 0 | 10 | -0.6230 | 0.2644 | -0.8121 | -0.4339 | 1.0000 |  |  |
| D3b_mixed_vs_imagenet | supporting | avgpool final: adv_groups scratch_mixed minus imagenet != 0 | 10 | -0.6213 | 0.2406 | -0.7934 | -0.4492 | 0.0000 |  |  |
| D4b_grid_advantage_final | supporting | scratch_mixed avgpool final: adv_grid > 0 | 10 | -0.0578 | 0.1238 | -0.1463 | 0.0308 | 0.9129 |  |  |
| D6_behavioral_ood_vs_baseline | primary | scratch_mixed final OOD matched: baseline_train_mean MAE minus model MAE > 0 | 10 | 13.9763 | 0.5474 | 13.5847 | 14.3679 | 0.0000 | 0.0000 | supported |
| D7d_behavioral_ood_groups_vs_random_mae | supporting | scratch_mixed final behavioral OOD matched: random MAE minus groups MAE > 0 | 10 | 0.0308 | 0.4929 | -0.3218 | 0.3834 | 0.4239 |  |  |
| D7_ood_grouping_advantage | primary | scratch_mixed avgpool final OOD: adv_groups > 0 | 10 | -0.4779 | 0.1503 | -0.5855 | -0.3704 | 1.0000 | 1.0000 | opposite direction |
| D7b_ood_minus_id_advantage | supporting | scratch_mixed avgpool final: OOD adv_groups minus ID adv_groups != 0 | 10 | -0.0592 | 0.2333 | -0.2261 | 0.1077 | 0.4431 |  |  |
| D7c_imagenet_ood_advantage | supporting | imagenet avgpool OOD: adv_groups > 0 | 10 | -0.2961 | 0.3359 | -0.5364 | -0.0557 | 0.9894 |  |  |
| D7e_repr_ood_groups_vs_random_mae | supporting | scratch_mixed avgpool final OOD: random MAE minus groups MAE > 0 | 10 | 0.0949 | 0.8130 | -0.4867 | 0.6765 | 0.3603 |  |  |

## In-Distribution Weber Fractions (`avgpool`)

| condition | tag | epoch | arrangement | w_mean | w_raw_mean | choice_acc | decode_r | seeds_at_bound | seeds |
|---|---|---|---|---|---|---|---|---|---|
| imagenet | pretrained | -1 | grid | 0.112 | 0.118 | 0.920 | 0.965 | 0 | 10 |
| imagenet | pretrained | -1 | groups | 0.109 | 0.113 | 0.908 | 0.970 | 0 | 10 |
| imagenet | pretrained | -1 | random | 0.138 | 0.141 | 0.878 | 0.954 | 0 | 10 |
| scratch_mixed | ep0 | 0 | grid | 0.087 | 0.127 | 0.894 | 0.946 | 0 | 10 |
| scratch_mixed | ep0 | 0 | groups | 0.123 | 0.165 | 0.858 | 0.925 | 0 | 10 |
| scratch_mixed | ep0 | 0 | random | 0.088 | 0.127 | 0.894 | 0.943 | 0 | 10 |
| scratch_mixed | ep30 | 30 | grid | 0.033 | 0.040 | 0.981 | 0.998 | 0 | 10 |
| scratch_mixed | ep30 | 30 | groups | 0.046 | 0.050 | 0.971 | 0.994 | 0 | 10 |
| scratch_mixed | ep30 | 30 | random | 0.031 | 0.035 | 0.987 | 0.997 | 0 | 10 |
| scratch_random | ep0 | 0 | grid | 0.087 | 0.127 | 0.894 | 0.946 | 0 | 10 |
| scratch_random | ep0 | 0 | groups | 0.123 | 0.165 | 0.858 | 0.925 | 0 | 10 |
| scratch_random | ep0 | 0 | random | 0.088 | 0.127 | 0.894 | 0.943 | 0 | 10 |
| scratch_random | ep30 | 30 | grid | 0.043 | 0.051 | 0.966 | 0.997 | 0 | 10 |
| scratch_random | ep30 | 30 | groups | 0.054 | 0.059 | 0.963 | 0.991 | 0 | 10 |
| scratch_random | ep30 | 30 | random | 0.029 | 0.034 | 0.989 | 0.997 | 0 | 10 |

## Behavioral Regression Generalization (matched counts)

| condition | split | arrangement | mae | rmse | mean_signed_err | rel_err | exact_acc | pearson_r | log_bias | seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_train_mean | id_test | all | 3.722 | 4.484 | -1.833 | 0.390 | 0.148 |  | -0.104 | 10 |
| baseline_train_mean | ood_test | all | 15.692 | 16.258 | -15.692 | 0.637 | 0.000 |  | -1.030 | 10 |
| scratch_mixed | id_test | all | 0.368 | 0.595 | -0.013 | 0.034 | 0.767 | 0.990 | -0.004 | 10 |
| scratch_mixed | id_test | grid | 0.208 | 0.299 | -0.060 | 0.020 | 0.898 | 0.998 | -0.005 | 10 |
| scratch_mixed | id_test | groups | 0.526 | 0.793 | 0.016 | 0.047 | 0.633 | 0.982 | -0.002 | 10 |
| scratch_mixed | id_test | random | 0.233 | 0.320 | -0.021 | 0.024 | 0.885 | 0.998 | -0.006 | 10 |
| scratch_mixed | ood_test | all | 1.716 | 2.314 | 1.196 | 0.068 | 0.235 | 0.943 | 0.042 | 10 |
| scratch_mixed | ood_test | grid | 1.859 | 2.443 | 1.482 | 0.074 | 0.209 | 0.945 | 0.054 | 10 |
| scratch_mixed | ood_test | groups | 1.664 | 2.279 | 0.935 | 0.066 | 0.246 | 0.934 | 0.032 | 10 |
| scratch_mixed | ood_test | random | 1.695 | 2.191 | 1.517 | 0.066 | 0.235 | 0.974 | 0.054 | 10 |
| scratch_random | id_test | all | 0.973 | 2.143 | 0.639 | 0.091 | 0.625 | 0.906 | 0.046 | 10 |
| scratch_random | id_test | grid | 0.305 | 0.496 | 0.176 | 0.027 | 0.822 | 0.995 | 0.016 | 10 |
| scratch_random | id_test | groups | 1.764 | 3.061 | 1.230 | 0.165 | 0.344 | 0.843 | 0.088 | 10 |
| scratch_random | id_test | random | 0.171 | 0.235 | 0.004 | 0.018 | 0.949 | 0.999 | -0.001 | 10 |
| scratch_random | ood_test | all | 1.870 | 2.723 | 0.767 | 0.077 | 0.235 | 0.861 | 0.026 | 10 |
| scratch_random | ood_test | grid | 2.518 | 3.293 | 2.376 | 0.104 | 0.194 | 0.907 | 0.090 | 10 |
| scratch_random | ood_test | groups | 1.952 | 2.858 | 0.073 | 0.081 | 0.202 | 0.830 | -0.002 | 10 |
| scratch_random | ood_test | random | 1.032 | 1.361 | 0.777 | 0.040 | 0.352 | 0.979 | 0.028 | 10 |

## Representational Generalization (`avgpool`, ID-fitted frozen decoder)

| condition | tag | split | arrangement | w_mean | mae | mean_signed_err | rel_err | log_bias | log_r | seeds_at_bound | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | pretrained | id_test | grid | 0.113 | 0.942 | -0.155 | 0.098 | -0.002 | 0.965 | 0 | 10 |
| imagenet | pretrained | id_test | groups | 0.107 | 0.848 | -0.114 | 0.089 | -0.000 | 0.970 | 0 | 10 |
| imagenet | pretrained | id_test | random | 0.139 | 1.048 | -0.123 | 0.112 | 0.000 | 0.953 | 0 | 10 |
| imagenet | pretrained | ood_test | grid | 0.346 | 6.997 | -6.982 | 0.274 | -0.332 | 0.494 | 0 | 10 |
| imagenet | pretrained | ood_test | groups | 0.355 | 6.759 | -6.741 | 0.263 | -0.317 | 0.450 | 0 | 10 |
| imagenet | pretrained | ood_test | random | 0.275 | 5.829 | -5.772 | 0.227 | -0.265 | 0.545 | 0 | 10 |
| scratch_mixed | ep0 | id_test | grid | 0.089 | 1.249 | -0.012 | 0.122 | -0.003 | 0.946 | 0 | 10 |
| scratch_mixed | ep0 | id_test | groups | 0.122 | 1.427 | -0.046 | 0.144 | -0.003 | 0.925 | 0 | 10 |
| scratch_mixed | ep0 | id_test | random | 0.087 | 1.258 | -0.032 | 0.125 | -0.001 | 0.943 | 0 | 10 |
| scratch_mixed | ep0 | ood_test | grid | 0.064 | 9.958 | 9.237 | 0.383 | 0.265 | 0.838 | 0 | 10 |
| scratch_mixed | ep0 | ood_test | groups | 0.074 | 7.587 | 6.323 | 0.297 | 0.182 | 0.797 | 0 | 10 |
| scratch_mixed | ep0 | ood_test | random | 0.059 | 9.116 | 8.344 | 0.353 | 0.241 | 0.833 | 0 | 10 |
| scratch_mixed | ep30 | id_test | grid | 0.034 | 0.255 | 0.005 | 0.025 | -0.000 | 0.998 | 0 | 10 |
| scratch_mixed | ep30 | id_test | groups | 0.047 | 0.419 | 0.026 | 0.040 | 0.000 | 0.994 | 0 | 10 |
| scratch_mixed | ep30 | id_test | random | 0.031 | 0.312 | 0.014 | 0.031 | 0.000 | 0.997 | 0 | 10 |
| scratch_mixed | ep30 | ood_test | grid | 0.039 | 3.665 | 3.635 | 0.141 | 0.127 | 0.968 | 0 | 10 |
| scratch_mixed | ep30 | ood_test | groups | 0.049 | 3.019 | 2.728 | 0.117 | 0.094 | 0.942 | 0 | 10 |
| scratch_mixed | ep30 | ood_test | random | 0.030 | 3.114 | 3.039 | 0.119 | 0.105 | 0.969 | 0 | 10 |
| scratch_random | ep0 | id_test | grid | 0.089 | 1.249 | -0.012 | 0.122 | -0.003 | 0.946 | 0 | 10 |
| scratch_random | ep0 | id_test | groups | 0.122 | 1.427 | -0.046 | 0.144 | -0.003 | 0.925 | 0 | 10 |
| scratch_random | ep0 | id_test | random | 0.087 | 1.258 | -0.032 | 0.125 | -0.001 | 0.943 | 0 | 10 |
| scratch_random | ep0 | ood_test | grid | 0.064 | 9.958 | 9.237 | 0.383 | 0.265 | 0.838 | 0 | 10 |
| scratch_random | ep0 | ood_test | groups | 0.074 | 7.587 | 6.323 | 0.297 | 0.182 | 0.797 | 0 | 10 |
| scratch_random | ep0 | ood_test | random | 0.059 | 9.116 | 8.344 | 0.353 | 0.241 | 0.833 | 0 | 10 |
| scratch_random | ep30 | id_test | grid | 0.043 | 0.272 | 0.011 | 0.026 | 0.000 | 0.997 | 0 | 10 |
| scratch_random | ep30 | id_test | groups | 0.055 | 0.515 | 0.016 | 0.050 | 0.000 | 0.991 | 0 | 10 |
| scratch_random | ep30 | id_test | random | 0.029 | 0.282 | 0.008 | 0.028 | -0.000 | 0.997 | 0 | 10 |
| scratch_random | ep30 | ood_test | grid | 0.051 | 2.597 | 2.476 | 0.102 | 0.090 | 0.960 | 0 | 10 |
| scratch_random | ep30 | ood_test | groups | 0.054 | 3.762 | 3.477 | 0.145 | 0.117 | 0.934 | 0 | 10 |
| scratch_random | ep30 | ood_test | random | 0.033 | 1.934 | 1.729 | 0.075 | 0.061 | 0.969 | 0 | 10 |

## Figures

![fig1_training_dynamics.png](figures/fig1_training_dynamics.png)

![fig2_representation_development.png](figures/fig2_representation_development.png)

![fig3_layer_by_epoch_heatmaps.png](figures/fig3_layer_by_epoch_heatmaps.png)

![fig4_grouping_advantage_development.png](figures/fig4_grouping_advantage_development.png)

![fig5_numerosity_extrapolation.png](figures/fig5_numerosity_extrapolation.png)

![fig6_ood_performance.png](figures/fig6_ood_performance.png)

![fig7_id_vs_ood_grouping_advantage.png](figures/fig7_id_vs_ood_grouping_advantage.png)
