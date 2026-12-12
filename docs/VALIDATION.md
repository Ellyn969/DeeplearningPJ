# Release validation

The final report source is commit `1c356519dab73022f52912bb274705a6b45ac825` of [dl-report](https://github.com/Ellyn969/dl-report). Checks performed during this code/data export are separate from the original model experiments.

- The original frozen data loader passed before export. Final sample IDs, labels, rule text, grouping, row order and media hashes were preserved. Video, scene and action-block separation across train, validation and test was checked.
- The N3 full/queryoff/mean/null implementations were compared against the original final implementations on CPU. Initial parameters, evaluation outputs, detailed tensors, weighted-loss gradients and AdamW updates were bitwise equal. Real video pixel tensors, PTS/geometry metadata, spatial pooling, coverage and deterministic sample orders also matched.
- Twenty-six core AutoEval and Qwen function/class definitions were independently compared with their source implementations by Python syntax tree; the mathematical kernels and strict Qwen loader were unchanged by relocation.
- The saved-output audit recomputed 39 test settings, 13 paired contrasts and 2,000 shared action-block bootstrap draws, plus 46 validation prediction sets and 18 matched decision settings.
- The analysis scripts reproduced four fitted offsets, seven stratified contrasts, 66 window conditions and all 70 contact-probe scores. The probe refit maximum score error was zero.
- Media preparation passed exact-copy, repeated verification, corrupted-file rejection and directory-containment checks. It does not overwrite mismatching media.
- The release content audit found no credential values, connection configurations or private machine/account paths. The bootstrap and probe binary files were separately loaded with `allow_pickle=False` and verified to contain only finite numerical arrays.

These checks validate the export and the preserved computations. They do not constitute a fresh full GPU training campaign. Pretrained model extraction, all final training runs, hardware measurements and exact reconstruction of externally downloaded media have not been repeated in the reorganized package. The original predictions and measurement boundaries remain the reference.

Run the maintained checks from the checkout root:

```bash
python -m pytest -q
python results/verify_results.py
python analysis/fit_offsets.py
python analysis/supporting_checks.py
python analysis/contact_probe.py --refit
python tools/audit_release.py
```

Use a model-specific environment from [REPRODUCING.md](REPRODUCING.md) for its tests and commands. The audit tool scans the release filesystem; it does not certify unrelated repository history or external release attachments.
