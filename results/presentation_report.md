# Grid Search Presentation Report

**Note:** This report includes compliance-only and repetition-only summaries.

## Experiment Config
| run_time_utc | grid_size | adapters | lrs | rs | alphas | dropouts | epochs | lora_targets | stage1_seeds | stage2_seeds | stage2_top_k | stage2_by_adapter | train_data | prompts_path | baseline_path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-03-14 18:35:33 UTC | 54 | lora,dora | 1e-3,5e-4,3e-4 | 4,8,16 | 8,16,32 | 0.05 | 10 | q,v | 42 | 42,43,44 | 5 | False | data/patch_dataset.jsonl | eval/prompts.jsonl | results/baseline_outputs.jsonl |

## Top 3 (Ending Compliance, Compliance-only)
| run_name | adapter | lr | r | alpha | dropout | epochs | lora_targets | model_path | generations_path | seeds | repetition_4gram_rate_mean | token_repetition_rate_mean | average_output_length | ending_compliance_rate | num_samples | distinct_2_mean | baseline_ending_compliance_rate | baseline_distinct_2_mean | baseline_repetition_4gram_rate_mean | baseline_token_repetition_rate_mean | baseline_average_output_length | delta_ending_compliance_rate | delta_distinct_2_mean | delta_repetition_4gram_rate_mean | delta_token_repetition_rate_mean | delta_average_output_length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dora_lr0.001_r4_a8_d0.05_e10 | dora | 0.001 | 4 | 8 | 0.05 | 10 | q,v | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/models/dora_lr0.001_r4_a8_d0.05_e10.pth | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/generations/dora_lr0.001_r4_a8_d0.05_e10.jsonl | 42,43,44 | 0.0042 | 0.3216 | 60.2467 | 0.9267 | 100.0 | 0.9273 | 0.01 | 0.9132 | 0.0052 | 0.4079 | 120.33 | 0.9167 | 0.0141 | -0.001 | -0.0863 | -60.0833 |
| lora_lr0.001_r8_a16_d0.05_e10 | lora | 0.001 | 8 | 16 | 0.05 | 10 | q,v | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/models/lora_lr0.001_r8_a16_d0.05_e10.pth | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/generations/lora_lr0.001_r8_a16_d0.05_e10.jsonl | 42,43,44 | 0.001 | 0.3524 | 73.1033 | 0.9033 | 100.0 | 0.9472 | 0.01 | 0.9132 | 0.0052 | 0.4079 | 120.33 | 0.8933 | 0.034 | -0.0041 | -0.0555 | -47.2267 |
| dora_lr0.001_r16_a16_d0.05_e10 | dora | 0.001 | 16 | 16 | 0.05 | 10 | q,v | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/models/dora_lr0.001_r16_a16_d0.05_e10.pth | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/generations/dora_lr0.001_r16_a16_d0.05_e10.jsonl | 42,43,44 | 0.0019 | 0.3567 | 71.24 | 0.89 | 100.0 | 0.9429 | 0.01 | 0.9132 | 0.0052 | 0.4079 | 120.33 | 0.88 | 0.0298 | -0.0033 | -0.0512 | -49.09 |

## Best vs Baseline
| run_name | adapter | lr | r | alpha | dropout | epochs | lora_targets | model_path | generations_path | seeds | repetition_4gram_rate_mean | token_repetition_rate_mean | average_output_length | ending_compliance_rate | num_samples | distinct_2_mean | baseline_ending_compliance_rate | baseline_distinct_2_mean | baseline_repetition_4gram_rate_mean | baseline_token_repetition_rate_mean | baseline_average_output_length | delta_ending_compliance_rate | delta_distinct_2_mean | delta_repetition_4gram_rate_mean | delta_token_repetition_rate_mean | delta_average_output_length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dora_lr0.001_r4_a8_d0.05_e10 | dora | 0.001 | 4 | 8 | 0.05 | 10 | q,v | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/models/dora_lr0.001_r4_a8_d0.05_e10.pth | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/generations/dora_lr0.001_r4_a8_d0.05_e10.jsonl | 42,43,44 | 0.0042 | 0.3216 | 60.2467 | 0.9267 | 100.0 | 0.9273 | 0.01 | 0.9132 | 0.0052 | 0.4079 | 120.33 | 0.9167 | 0.0141 | -0.001 | -0.0863 | -60.0833 |

## LoRA vs DoRA (Average, Compliance-only)
| adapter | ending_compliance_rate_mean | ending_compliance_rate_std | distinct_2_mean | repetition_4gram_rate_mean | avg_output_length | delta_ending_compliance_rate_mean |
| --- | --- | --- | --- | --- | --- | --- |
| dora | 0.6195074074074074 | 0.2572979669355625 | 0.9286407407407408 | 0.003211111111111111 | 81.5958037037037 | 0.6095074074074075 |
| lora | 0.5554296296296296 | 0.26950922606558936 | 0.9142370370370371 | 0.012133333333333333 | 85.3958037037037 | 0.5454296296296296 |

## Hyperparameter Summary (Mean by Value, Compliance-only)
| param | lr | ending_compliance_rate_mean | delta_ending_compliance_rate_mean | distinct_2_mean | r | alpha | dropout | epochs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr | 0.0003 | 0.4977777777777777 | 0.48777777777777775 | 0.9315333333333334 | nan | nan | nan | nan |
| lr | 0.0005 | 0.6011111111111112 | 0.5911111111111111 | 0.9240166666666667 | nan | nan | nan | nan |
| lr | 0.001 | 0.6635166666666666 | 0.6535166666666666 | 0.9087666666666667 | nan | nan | nan | nan |
| r | nan | 0.5875944444444444 | 0.5775944444444444 | 0.9227333333333334 | 4.0 | nan | nan | nan |
| r | nan | 0.5851833333333334 | 0.5751833333333333 | 0.9221111111111111 | 8.0 | nan | nan | nan |
| r | nan | 0.5896277777777779 | 0.5796277777777779 | 0.9194722222222222 | 16.0 | nan | nan | nan |
| alpha | nan | 0.7514833333333333 | 0.7414833333333334 | 0.9108333333333333 | nan | 8.0 | nan | nan |
| alpha | nan | 0.7648111111111111 | 0.7548111111111111 | 0.9414 | nan | 16.0 | nan | nan |
| alpha | nan | 0.24611111111111109 | 0.2361111111111111 | 0.9120833333333334 | nan | 32.0 | nan | nan |
| dropout | nan | 0.5874685185185184 | 0.5774685185185185 | 0.9214388888888889 | nan | nan | 0.05 | nan |
| epochs | nan | 0.5874685185185184 | 0.5774685185185185 | 0.9214388888888889 | nan | nan | nan | 10.0 |

## Repetition-only Summary (Lower repetition is better)
| run_name | adapter | lr | r | alpha | dropout | epochs | lora_targets | model_path | generations_path | seeds | repetition_4gram_rate_mean | token_repetition_rate_mean | average_output_length | ending_compliance_rate | num_samples | distinct_2_mean | baseline_distinct_2_mean | baseline_repetition_4gram_rate_mean | baseline_token_repetition_rate_mean | baseline_average_output_length | delta_distinct_2_mean | delta_repetition_4gram_rate_mean | delta_token_repetition_rate_mean | delta_average_output_length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dora_lr0.0003_r16_a8_d0.05_e10 | dora | 0.0003 | 16 | 8 | 0.05 | 10 | q,v | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/models/dora_lr0.0003_r16_a8_d0.05_e10.pth | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/generations/dora_lr0.0003_r16_a8_d0.05_e10.jsonl | 42 | 0.0014 | 0.413 | 99.73 | nan | 100.0 | 0.921 | 0.8356 | 0.0193 | 0.4984 | 135.38 | 0.0854 | -0.018 | -0.0853 | -35.65 |
| lora_lr0.0003_r16_a8_d0.05_e10 | lora | 0.0003 | 16 | 8 | 0.05 | 10 | q,v | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/models/lora_lr0.0003_r16_a8_d0.05_e10.pth | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/generations/lora_lr0.0003_r16_a8_d0.05_e10.jsonl | 42 | 0.0016 | 0.4115 | 97.89 | nan | 100.0 | 0.9212 | 0.8356 | 0.0193 | 0.4984 | 135.38 | 0.0857 | -0.0178 | -0.0868 | -37.49 |
| lora_lr0.0003_r4_a8_d0.05_e10 | lora | 0.0003 | 4 | 8 | 0.05 | 10 | q,v | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/models/lora_lr0.0003_r4_a8_d0.05_e10.pth | /Users/soyeonpark/Projects/courses/stat359/student/final_project/results/grid_search_2/generations/lora_lr0.0003_r4_a8_d0.05_e10.jsonl | 42 | 0.0016 | 0.3997 | 102.48 | nan | 100.0 | 0.9275 | 0.8356 | 0.0193 | 0.4984 | 135.38 | 0.0919 | -0.0177 | -0.0986 | -32.9 |

## Compliance vs Repetition (Paired Summary)
Saved table: `compliance_vs_repetition_summary.csv`

## Pareto Frontier (Compliance vs Repetition)
Saved table: `pareto_compliance_vs_repetition.csv`

## Best Compliance vs Best Repetition
Saved table: `best_compliance_vs_best_repetition.csv`

## Baseline vs Best LoRA/DoRA (Key Metrics)
Saved table: `baseline_vs_best_lora_dora.csv`

## LR Averages
Saved table: `lr_averages.csv`

## Grid Tables (Compliance)
Saved tables: `grid_compliance_ending_compliance_rate.csv`, `grid_compliance_distinct_2.csv`, `grid_compliance_token_repetition_rate.csv`, `grid_compliance_repetition_4gram_rate.csv`, `grid_compliance_output_length.csv`

## Grid Tables (Repetition)
Saved tables: `grid_repetition_distinct_2.csv`, `grid_repetition_token_repetition_rate.csv`, `grid_repetition_repetition_4gram_rate.csv`, `grid_repetition_output_length.csv`

## Plots
### Ending Compliance (Top 20)
![Ending Compliance](plots/ending_compliance_rate_top20.png)

### Distinct-2 (Top 20)
![Distinct-2](plots/distinct_2_mean_top20.png)

### Repetition 4-gram (Bottom 20)
![Repetition 4-gram](plots/repetition_4gram_rate_mean_bottom20.png)

### Repetition-only (Bottom 20)
![Repetition-only 4-gram](plots/repetition_only_4gram_rate_bottom20.png)

### Repetition-only Distinct-2 (Top 20)
![Repetition-only Distinct-2](plots/repetition_only_distinct_2_top20.png)

### Length vs Ending Compliance (Compliance-only)
![Length vs Ending Compliance](plots/length_vs_ending_compliance.png)

### Length Distribution Summary
![Length Distribution Summary](plots/length_distribution_summary.png)

Saved table: `length_distribution_summary.csv`

### Story-level Length vs Ending Compliance (Best Models)
![Best Models Length vs Compliance](plots/length_vs_ending_compliance_best_models.png)

### Baseline vs Best
![Baseline vs Best](plots/baseline_vs_best.png)

### Adapter Mean ± Std
![Adapter Mean Std](plots/adapter_mean_std_ending_compliance.png)

![Adapter Mean Repetition](plots/adapter_mean_repetition.png)

### Hyperparameter Effects
#### ending_compliance_rate vs lr
![ending_compliance_rate vs lr](plots/param_lr_ending_compliance.png)

#### repetition_4gram_rate_mean vs lr
![repetition_4gram_rate_mean vs lr](plots/param_lr_repetition.png)

#### ending_compliance_rate vs r
![ending_compliance_rate vs r](plots/param_r_ending_compliance.png)

#### repetition_4gram_rate_mean vs r
![repetition_4gram_rate_mean vs r](plots/param_r_repetition.png)

#### ending_compliance_rate vs alpha
![ending_compliance_rate vs alpha](plots/param_alpha_ending_compliance.png)

#### repetition_4gram_rate_mean vs alpha
![repetition_4gram_rate_mean vs alpha](plots/param_alpha_repetition.png)

#### ending_compliance_rate vs dropout
![ending_compliance_rate vs dropout](plots/param_dropout_ending_compliance.png)

#### repetition_4gram_rate_mean vs dropout
![repetition_4gram_rate_mean vs dropout](plots/param_dropout_repetition.png)

#### ending_compliance_rate vs epochs
![ending_compliance_rate vs epochs](plots/param_epochs_ending_compliance.png)

#### repetition_4gram_rate_mean vs epochs
![repetition_4gram_rate_mean vs epochs](plots/param_epochs_repetition.png)

### Trade-off Scatter
![Tradeoff](plots/tradeoff_scatter.png)

