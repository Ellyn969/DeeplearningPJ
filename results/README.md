# Final experimental results

These records support the final [project report](https://github.com/Ellyn969/dl-report), source revision `1c35651`. Scientific values, sample identities and seed assignments are preserved. The release uses the final data only: 1,977 training, 452 validation and 319 test pairs. Class order is **violated / followed / cannot be determined (0/1/2)**.

Run the checks from the repository root after installing NumPy:

```sh
python results/verify_results.py
python analysis/fit_offsets.py
python analysis/supporting_checks.py
python analysis/contact_probe.py --refit
```

The first command recalculates all **39 test model/settings**, their **13 paired contrasts**, and all **2,000 shared action-block bootstrap draws**. It also checks **46 validation prediction sets**, **18 matched decision settings**, and the same-rule pair results against the archived reference values. Labels come directly from `data/final`; there is no separate scoring gold to drift out of sync.

The other commands reproduce the four fitted decision-offset vectors, seven development stratified comparisons, 66 window conditions, and the five contact-probe arms. The contact-probe refit uses 14 points and only small CPU ridge solves. These commands perform no backbone training or video inference and modify no files.

| File or directory | Contents |
|---|---|
| `prediction_index.json` | Model, seed, checkpoint rule, output file and original prediction-file hash |
| `test/predictions/` | 9 Qwen logits files, 14 N3 probability files and 4 AutoEval generated-output files; exactly 319 rows each |
| `test/*_metrics.json` | Final held-out metrics, per-class errors, paired differences and intervals |
| `validation/predictions/` | Selected systems, matched QP1, P2 refits, original epoch-ten Qwen heads and fixed-epoch N3 controls |
| `development_summary.json` | Selected development systems and QP1/P2 summaries |
| `decision_offsets.json`, `decision_oof.jsonl` | Fixed ordinary/balanced offsets and both arms' five-fold training-action logits |
| `decisions_and_robustness.json` | Matched decision results, generator/action weighting and checkpoint sensitivity |
| `same_rule_pairs.jsonl` | 26 development pairs with shared rule text and different labels |
| `n3_controls.json` | Full, queryoff, mean and null at fixed epoch 30, three paired seeds |
| `development_interventions.json` | Conditional-query mismatch summaries and development control differences |
| `window_conditions.csv`, `window_cases.json`, `window_diagnostic.json` | Three reviewed training videos, two fixed heads, eleven conditions per case/head |
| `contact_probe/` | Final 14 human-labeled positions, compact extracted arrays, cross-validation scores and summaries |
| `deployment_costs.json` | Actual N3 and Qwen latency/memory measurements and measurement boundaries |

Offsets are derived from training-action out-of-fold scores. The twelve offset-adjusted test settings reuse the six QP1 logits files; they are not additional trained models. P2's frozen-Qwen refits reuse the QP1 joint arm, so duplicate prediction files are omitted.

Means average per-seed metrics rather than an ensemble's probabilities. Standard deviations use `ddof=1`. Bootstrap intervals resample complete action blocks and are conditional on the fixed models. Development selection and diagnostics are separate from held-out performance. Window interventions have no new classification labels; the contact probe concerns training videos. Cross-hardware cost measurements do not establish a controlled speedup.

Large pretrained weights, full feature caches and experiment checkpoints are not part of these result records. The small contact-probe arrays are included because they permit exact numerical reproduction of that appendix analysis. See [experiments](../docs/EXPERIMENTS.md) for model-to-result mapping and reproduction scope.
