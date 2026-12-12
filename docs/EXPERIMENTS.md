# Experiments in the final report

The release follows [Pretrained Representations and Adaptation for Rule-Level Video Physics Evaluation](https://github.com/Ellyn969/dl-report), revision `1c35651`. It retains the final methods, their necessary controls and negative findings. Earlier dataset revisions, infrastructure sessions, abandoned models and the sampling-policy experiment removed from the manuscript are outside this release.

The shared final dataset contains **1,977 / 452 / 319** training/validation/test pairs; the table below distinguishes development studies from held-out evaluations. The 319 test pairs comprise 130 videos in 22 action blocks, with class support **80 violated / 212 followed / 27 cannot be determined**. See [DATA.md](DATA.md) for sources and isolation rules. Supervised unseen actions do not establish absence of backbone pretraining exposure.

| Study | Final comparison and selection | Implementation | Released evidence |
|---|---|---|---|
| Qwen matched input (QP1) | Frozen video + rule versus rule only; fixed epoch 10; paired seeds 20261140/41/42 | `videorule.qwen.cli` extraction and `train-head` | `results/test/qwen_metrics.json`; QP1 validation/test logits |
| Qwen adaptation | Q-Frozen, Q-Lang, Q-LangVision; one seed 20261130; validation-selected epoch 5 after ten epochs | `videorule.qwen.cli` online training and prediction | Same held-out summary; selected validation predictions |
| Qwen readout refit (P2) | Freeze epoch-ten representations/adapters and train fresh heads; seeds 20261140/41/42; fixed epoch 10 | Adapted-feature extraction followed by `train-head` | `results/development_summary.json`; P2 and original epoch-ten predictions |
| AutoEval conditional queries | R0 base rule-only model; R1 ungated update; R2 rule-gated update. R1/R2 are parameter matched. Two seeds 20261130/31; three-epoch training with validation selection | `videorule.autoeval.cli` | R0/R1/R2 validation predictions; R1/R2 held-out predictions and contrasts |
| VideoMAE N3 selected | Compact hierarchical spatial reader, seeds 20261130/31; at most 30 epochs, patience 5 | `videorule.videomae` | N3 selected validation/test predictions; P1-W text reference |
| N3 matched spatial readouts | Full/queryoff/mean/null; same initialization/order within seeds 20261230/31/32; fixed epoch 30 | `videorule.videomae` and `videorule.videomae_model` | `results/n3_controls.json`; all twelve validation/test prediction sets |
| VideoMAE–MiniLM joint reader | Full/null/queryoff; seeds 20261130/31; validation selection | `videorule.vm_joint`, `videorule.vm_joint_train` | Joint validation predictions and conditional mismatch summaries |
| Matched decision offsets | Ordinary or class-balanced NLL, separately fitted for both QP1 inputs using five-fold training-action OOF logits; L2 coefficient 0.001 | `analysis/fit_offsets.py` | `results/decision_oof.jsonl`, `decision_offsets.json`, both split summaries |
| Reliability and robustness | Same-rule/different-label pairs; generator subsets; equal action-block weights; leave-one-block sensitivity | `results/verify_results.py`, `analysis/supporting_checks.py` | Final validation predictions, `same_rule_pairs.jsonl`, `decisions_and_robustness.json` |
| Window and contact-state diagnostics | Three reviewed training videos × two heads × eleven conditions; separate seven-video, 14-position probe with six held-out components | `analysis/supporting_checks.py`, `analysis/contact_probe.py` | All window probabilities; probe arrays, labels, scores and fold summaries |
| Deployment measurements | VideoMAE on RTX 4060 Laptop; Qwen on A800; measured requests and cache boundaries retained | Archived measurements | `results/deployment_costs.json` |

The main held-out input comparison is **54.87 ± 1.04%** macro-F1 for frozen Qwen video + rule versus **41.38 ± 2.13%** for rule only, a **13.49 percentage-point** gain. Additional adaptation and conditional readouts do not establish consistent improvements. The release preserves those controls and class-specific failures rather than selecting only favorable results.

## Reproduce the published calculations

These commands use NumPy and included final outputs. They need no model downloads or GPU:

```sh
python results/verify_results.py
python analysis/fit_offsets.py
python analysis/supporting_checks.py
python analysis/contact_probe.py --refit
```

The checks cover exact sample identity/order, final labels, confusion counts, macro-F1, accuracy, Qwen NLL/Brier scores, test action-block intervals, paired contrasts, fold separation and the supporting diagnostics. The contact-state refit reproduces the original held-out scores from the released 14-position arrays. It does not train N3 again.

## Run models again

Model commands are provided through these entry points:

```sh
python -m videorule.videomae --help
python -m videorule.qwen.cli --help
python -m videorule.autoeval.cli --help
python -m videorule.vm_joint_train --help
```

A new model run requires source videos, the declared pretrained models, and newly extracted compatible features. Refer to the repository README and each command's help for installation, model paths and input arguments. Paths are supplied locally; machine/account deployment configuration is not part of the experiment definition.

For QP1, extract Q-Frozen features separately with `--arm Joint` and `--arm Text`, and train each arm with `train-head --selection fixed` for seeds **20261140, 20261141, 20261142**. Preserve the same initialization and sample order within each seed. The text prompt is the same task wording with the video removed; it is not a separately optimized text-only prompt.

For P2, extract joint features from each adaptation run's **epoch-ten `latest.pt`**, then use the same three fresh head seeds and fixed ten-epoch recipe. Do not extract from the validation-selected epoch-five checkpoint. The frozen-Qwen refits equal the QP1 joint arm and are not an independent replication.

The released model code is reorganized around the final protocol. The saved result checks establish reproduction of the published calculations; they do not claim that an unexecuted fresh full training campaign will be bit-identical on another environment. Original large training checkpoints and full feature caches are omitted. Hardware timings are archived observations and must be remeasured on a new deployment.

## Interpretation

Report each seed separately before averaging. A three-seed head study is not three independent backbone adaptations. Validation-selected N3 heads and the fresh fixed-epoch N3 controls have different selection rules. AutoEval uses VideoCon-Physics initialization with external domain supervision. Different preprocessing, pretraining, capacities and budgets make cross-system scores descriptive.

Test labels were reviewed with source labels visible. The test cohort and model/decision settings are fixed; test scores do not justify further parameter selection. The small CBD test support limits class-specific precision. The 26 same-rule pairs share endpoints, and four of the five common QP1 successes concern scooter-wheel rotation. Window masking has no reannotated classification gold. The contact probe uses already exposed training videos and does not identify a consistent spatial-pooling bottleneck.
