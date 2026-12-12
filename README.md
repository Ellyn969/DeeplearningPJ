# Rule-level video physics evaluation

Code, final data manifests and experimental evidence for **Pretrained Representations and Adaptation for Rule-Level Video Physics Evaluation**.

Given a video and a physical proposition, the task predicts **violated**, **followed**, or **cannot be determined from visual evidence (CBD)**. The study compares three routes: an AutoEval architecture adaptation, Qwen3-VL representations and adaptation, and compact VideoMAE readers. Train, validation and test have disjoint action groups, scenes and videos.

[Report and paper source](https://github.com/Ellyn969/dl-report) · [Data](docs/DATA.md) · [Experiments](docs/EXPERIMENTS.md) · [Reproduction](docs/REPRODUCING.md) · [Third-party notices](docs/THIRD_PARTY.md)

## Main result

On the same **319 reviewed held-out pairs**, adding video to frozen Qwen representations increases macro-F1 from **41.38% to 54.87%** under matched linear-head training: **+13.49 percentage points**, with positive differences across three paired head seeds. Additional adaptation and conditional readouts do not show consistent gains. A larger video–text performance gap can coexist with worse absolute decisions.

These are within-system comparisons. The three routes have different pretrained representations and compute requirements, so their scores do not establish a controlled architecture ranking. Test review was source-label-visible; the released data document review coverage and provenance.

## What is included

| Directory | Contents |
|---|---|
| `src/` | Model implementations, data validation and reusable training/inference components |
| `configs/`, `scripts/` | Final experimental settings and portable execution entry points |
| `data/final/` | 1,977 training, 452 validation and 319 test pairs; grouping, source URLs and integrity hashes |
| `results/` | Per-sample predictions, decision offsets and compact evidence supporting report tables and diagnostics |
| `tests/` | Checks of model behavior and release data |
| `tools/` | Media preparation and release-content audit |

This release keeps one final data protocol. Superseded data-development packages, annotation interfaces, failed deployment attempts, scheduler wrappers and writing/presentation drafts are outside the release. Necessary controls and negative results remain alongside the reported methods. Downloaded weights, video files, full backbone feature caches and trained checkpoints are not bundled. Small numerical contact-probe matrices are included to reproduce that diagnostic.

## Get started

Recompute the released results from the checkout root:

```bash
python3 -m venv .venv-results
.venv-results/bin/python -m pip install numpy==2.2.6
.venv-results/bin/python results/verify_results.py
```

This needs no backbone, video download or new training. See [the experiment guide](docs/EXPERIMENTS.md) for the retained comparisons and diagnostics. Use [the reproduction guide](docs/REPRODUCING.md) to select a model environment; VideoMAE, Qwen and AutoEval use separate dependency sets.

Data and media acquisition are described in [DATA.md](docs/DATA.md). All media paths are relative to a caller-selected directory. Final sample IDs, labels, grouping and media hashes match the recorded experiments; this standalone export has its own integrity manifest.

The release ports the final research implementations to a portable layout. Offline checks and prediction rescoring verify the released artifacts. Full backbone extraction and end-to-end GPU retraining of this reorganized package have not been repeated; hardware-dependent reproduction should be checked against the included final predictions.

## License and citation

Original code and documentation are available under the [MIT license](LICENSE). External model weights, source annotations and videos retain their own terms; see [THIRD_PARTY.md](docs/THIRD_PARTY.md). The two Commons supplements are CC BY-SA 4.0 and are not relicensed by the code license.

Citation metadata are in [CITATION.cff](CITATION.cff). This is a course research report, not a claim of peer-reviewed publication.
