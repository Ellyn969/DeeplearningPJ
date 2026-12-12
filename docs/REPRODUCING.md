# Reproducing the final experiments

This release contains a new, standalone snapshot of the **final** train/validation/test data and the final implementations. Historical annotation workspaces, deployment scripts, and intermediate protocols are not runtime dependencies. The scientific settings and model math are retained; paths, command-line interfaces, and artifact manifests have been made portable.

The included predictions reproduce the reported numbers without model downloads: run `python results/verify_results.py`. See [EXPERIMENTS.md](EXPERIMENTS.md) for the exact experiment/result mapping and [DATA.md](DATA.md) for media preparation. Trained model checkpoints and feature caches are not included. Commands below regenerate them, and have **not** been run as a new full GPU campaign for this release. The unit tests and CPU numerical equivalence checks are recorded in [validation_equivalence.json](validation_equivalence.json).

## Environments

Run all commands from the repository root. Use separate environments: the three routes require incompatible Transformers versions. Editable installation is intentional because the command defaults locate this checkout's `configs/` and `data/` directories.

```bash
python3.12 -m venv .venv-video
.venv-video/bin/python -m pip install -r requirements-videomae.txt
.venv-video/bin/python -m pip install --no-deps -e .
.venv-video/bin/python -m pytest -q

python3.11 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install -r requirements-qwen.txt
.venv-qwen/bin/python -m pip install --no-deps -e .
.venv-qwen/bin/python -m pytest -q tests/test_qwen_math.py

python3.11 -m venv .venv-autoeval
.venv-autoeval/bin/python -m pip install -r requirements-autoeval.txt
.venv-autoeval/bin/python -m pip install --no-deps -e .
```

The recorded training environments used PyTorch CUDA wheels 2.7.1/cu126 for VideoMAE, 2.7.1/cu118 for Qwen, and 2.5.1/cu121 for AutoEval. If matching these builds, install the respective torch/torchvision wheels from the corresponding official PyTorch wheel index before the requirements file. CPU checks do not establish GPU throughput or whole-model reproduction. The published results remain the archived observations, rather than a promise of bitwise equality on different hardware.

## Final data and media

`data/final/` contains 1,977 training, 452 validation, and 319 test pairs. Labels are 0=violated, 1=followed, 2=cannot be determined from visual evidence. The loader checks the final manifest hashes, labels, video identities, and action/scene/video disjointness. It reads split metadata to verify isolation; optimization and model selection use only train/validation rows.

```bash
python tools/prepare_media.py --split all --download
```

The media tool preserves exact content hashes and explains any derivative that needs separately reconstructed media. Neither a changed download nor a missing label is silently accepted. Do not change the release manifests to bypass a failed check.

## VideoMAE N3 and its controls

```bash
.venv-video/bin/python scripts/download_models.py videomae
.venv-video/bin/python scripts/download_models.py minilm
.venv-video/bin/python -m videorule.videomae extract \
  --cache features/videomae --splits train validation --device cuda

.venv-video/bin/python -m videorule.videomae train \
  --cache features/videomae --arm full --seed 20261230 \
  --selection fixed --output runs/n3_full_20261230
```

For the controlled study, run `full`, `queryoff`, `mean`, and `null`, each with seeds 20261230/20261231/20261232 and `--selection fixed`. All four use the same initialization, sample order, inverse-frequency class weights, AdamW (learning rate 0.001; weight decay 0.01), batch 64 including the tail, gradient clipping 5, and exactly 30 epochs. `queryoff` removes the rule only from the spatial query; `mean` uses coverage-weighted pooling; `null` replaces video features, timestamps, duration, and geometry with constants. These are the report's N3 controls, not the separate joint-reader controls below.

The report's validation-selected N3 uses `--arm full --selection validation-best` and seeds 20261130/20261131: at most 30 epochs, patience 5, strict improvement in validation macro-F1, earliest epoch on ties. This is a separate selection policy from the controlled 30-epoch experiment.

```bash
.venv-video/bin/python -m videorule.videomae extract \
  --cache features/videomae --splits test --device cuda
.venv-video/bin/python -m videorule.videomae predict \
  --cache features/videomae --splits test \
  --checkpoint runs/n3_full_20261230/last.pt \
  --output runs/n3_full_20261230/test.jsonl
```

Use `best.pt` for validation-selected models. Feature manifests bind the model/input/code definitions, actual media hashes, and text/sample order. Adding a test split to the same cache does not invalidate its common extractor identity. `--device cpu` is an explicit supported alternative for this route; it can be much slower. The public cache reader uses host memory, so it does not reproduce the original GPU-resident cache timings.

## Qwen: input value, adaptation, and readout refitting

```bash
.venv-qwen/bin/python scripts/download_models.py qwen
.venv-qwen/bin/python -m videorule.qwen.cli extract \
  --variant Q-Frozen --arm Joint --splits train validation \
  --output features/qwen_joint
.venv-qwen/bin/python -m videorule.qwen.cli extract \
  --variant Q-Frozen --arm Text --splits train validation \
  --output features/qwen_text
.venv-qwen/bin/python -m videorule.qwen.cli train-head \
  --cache features/qwen_joint --seed 20261140 --selection fixed \
  --output runs/qp1_joint_20261140
```

Repeat the last command for both caches and seeds 20261140/20261141/20261142. QP1 uses the fixed epoch-10 head. Both arms train on CPU/FP32 with the original one-row accumulation arithmetic, effective batch 16 (the last batch has 9 pairs), the capped square-root class weights and the original loss divisor of the actual logical batch size, cosine schedule, and a shared initialization/order within each seed. No validation checkpoint selection is used for QP1.

The online adaptation study uses seed 20261130 and recipe R1, ten complete epochs, with its best checkpoint selected by validation macro-F1. Each variant starts from the same official base, not another variant's trained checkpoint.

```bash
.venv-qwen/bin/python -m videorule.qwen.cli train \
  --variant Q-Lang --seed 20261130 --output runs/qwen_lang
```

Repeat for `Q-Frozen` and `Q-LangVision`, with separate output directories. `Q-Lang` adapts language attention projections; `Q-LangVision` additionally adapts attention in the last four visual blocks. The strict loader checks every loaded backbone tensor against the pinned official checkpoint. The CLI saves `latest.pt` for resume and `best.pt` for the selected model; rerun the same command with `--resume` to continue its own checkpoint. `--max-seconds` requests a cooperative stop after a complete optimizer update. Resume only locally generated checkpoints whose origin you trust: online checkpoints include optimizer and RNG state.

For the P2 readout-refitting experiment, extract adapted representations with **the original run's epoch-10 `latest.pt`**, then use `train-head --selection fixed` at the same three QP1 seeds. Use the corresponding original epoch-10 head for the reference comparison. Do not substitute the validation-selected epoch-5 checkpoint in P2.

```bash
.venv-qwen/bin/python -m videorule.qwen.cli extract \
  --variant Q-Lang --checkpoint runs/qwen_lang/latest.pt \
  --arm Joint --splits train validation --output features/qwen_lang_epoch10
.venv-qwen/bin/python -m videorule.qwen.cli train-head \
  --cache features/qwen_lang_epoch10 --seed 20261140 --selection fixed \
  --output runs/p2_lang_20261140
```

To score a held-out model, create a separate test cache using the **same representation definition**, and pass it to `predict`. For QP1 the test cache uses the same frozen base and Joint/Text arm; for selected adaptation it uses the exact `best.pt` whose head is scored.

```bash
.venv-qwen/bin/python -m videorule.qwen.cli extract \
  --variant Q-Frozen --arm Joint --splits test --output features/qwen_joint_test
.venv-qwen/bin/python -m videorule.qwen.cli predict \
  --cache features/qwen_joint_test --splits test \
  --checkpoint runs/qp1_joint_20261140/last.pt \
  --output runs/qp1_joint_20261140/test.jsonl
```

The prediction command rejects incompatible Text/Joint, backbone, processor, adapter, code, and final-data identities. Public checkpoints use this release's standalone identity schema; archived private workspace checkpoints require an explicit conversion/audit and are not silently accepted.

## AutoEval architecture reference and query controls

Obtain the upstream code separately. Its license is documented in [THIRD_PARTY.md](THIRD_PARTY.md).

```bash
git clone https://github.com/Hritikbansal/videophy.git third_party/videophy2
git -C third_party/videophy2 checkout 01d366c979e4a82875852adbf427ccc036e7373a
.venv-autoeval/bin/python scripts/download_models.py autoeval
.venv-autoeval/bin/python -m videorule.autoeval.cli cache-rules \
  --splits train validation --output features/autoeval_rules
.venv-autoeval/bin/python -m videorule.autoeval.cli train \
  --weights models/videocon_physics --media-root data/media \
  --config configs/autoeval.json --rule-cache features/autoeval_rules \
  --variant R2 --seed 20261130 --learning-rate 0.0001 \
  --output runs/autoeval_R2_20261130
```

Set `VIDEOPHY2_UPSTREAM` to the `VIDEOPHY2` subdirectory if the upstream checkout is elsewhere. The pinned `videocon_physics` weights are the audited initialization used by this project, not a claim that this release is the official final AutoEval system.

Run R0/R1/R2 with seeds 20261130/20261131. All use three full epochs, microbatch one, effective batch eight, full-vocabulary digit-only cross entropy, inverse-square-root class weights (cap 3), and the fixed warmup/linear schedule in `configs/autoeval.json`. R0 is the rule-only baseline; R1 adds the unconditioned final-query residual; R2 adds the rule-conditioned residual. The training runner retains the original save/reload and complete validation-prediction check. The reported held-out comparison is R1/R2; R0 remains a development reference.

```bash
.venv-autoeval/bin/python -m videorule.autoeval.cli predict \
  --variant R2 --seed 20261130 --rule-cache features/autoeval_rules \
  --adapter runs/autoeval_R2_20261130/adapter_epoch2 \
  --splits test --output runs/autoeval_R2_20261130/test.jsonl
```

Replace `adapter_epoch2` with the `selected_adapter` recorded in that run's `report.json`; this is an example path, not a forced selection. Invalid generated answers remain parse failures and count as failed predictions. They are never converted to CBD.

## Joint VideoMAE–MiniLM reader

This secondary development study uses MiniLM's frozen first five layers, one adapted last block, and the same VideoMAE feature observations. It is distinct from N3. After creating the development VideoMAE cache:

```bash
.venv-video/bin/python scripts/prepare_vm_joint.py \
  --cache features/videomae --output features/vm_joint
.venv-video/bin/python -m videorule.vm_joint_train \
  --pack features/vm_joint --variant full --seed 20261130 \
  --output runs/vm_joint_full_20261130
```

Repeat full/null/queryoff for seeds 20261130/20261131. `configs/vm_joint.json` preserves the original batch 32, head/LoRA learning rates, 30-epoch maximum, and patience 5. The pack needs several GB of host memory and disk. This development-only study does not add an unreported test comparison.

## What has been verified

The release preparation ran data/hash/isolation checks, lightweight model and sampling tests, all entrypoint help checks, and independent original-versus-public comparisons. N3 initialization, forward outputs, losses, gradients, clipped norms, and optimizer updates agree exactly on CPU fixtures for all four arms. The original full-frame letterbox pixels and geometry agree. Qwen uses identical adapter parameterization, loss and optimizer kernels; random tiny-model CPU checks agree for all three variants, including trainable names and update tensors. AutoEval's final mathematical definitions and strict loaders were checked against the original source. These checks support the port's fidelity; they do not substitute for a new full GPU rerun or measurement of the reported costs.

## P1-W rule-only reference

P1-W is the original MiniLM LayerNorm–Linear(384,128)–GELU–Dropout(0.1)–Linear(128,3) classifier, with inverse-frequency training class weights. It is separate from the N3 null arm. It shares the fixed final MiniLM embeddings and optimizer settings, and selects the validation-best checkpoint with patience 5.

```bash
.venv-video/bin/python -m videorule.videomae train \
  --cache features/videomae --arm p1w --seed 20261130 \
  --selection validation-best --output runs/p1w_20261130
```

Repeat for seed 20261131. The P1-W model receives only the rule embedding, and the training data reader does not load video tensors for this arm.
