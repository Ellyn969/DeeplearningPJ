# Final data

`data/final/` contains one final dataset, with no development-version reconstruction dependency. The three labels are **0 violated, 1 followed, 2 cannot be determined from the visual evidence (CBD)**. CBD is a class, not a confidence threshold.

| Split | Pairs | Videos | Action blocks | Violated | Followed | CBD |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,977 | 743 | 76 | 333 | 1,468 | 176 |
| Validation | 452 | 163 | 26 | 116 | 283 | 53 |
| Test | 319 | 130 | 22 | 80 | 212 | 27 |

Video, scene-component and action-block identities are disjoint across all three splits. “Unseen action” refers to the evaluator's supervised training; backbone pretraining may have seen related actions. Do not resplit individual rules from the same video or scene.

The source is primarily [VideoPhy-2](https://huggingface.co/datasets/videophysics/videophy2_train). Train and validation are drawn from its training source. Test is drawn from its test source with protected action/scene boundaries. Two training pairs use full-frame temporal excerpts from Wikimedia Commons. Their authors, source pages, licenses, selected intervals, original/derived hashes and frame timestamp mappings are included. See [third-party notices](THIRD_PARTY.md). Media and pretrained weights are obtained separately under their source terms.

290 training pairs have explicit project classification review; the other training labels retain their source-dataset identity. Every validation and test pair has project review. Test review was source-label-visible, not blind independent annotation. Final IDs, rule strings, labels, row ordering, grouping and media hashes are preserved from the experimental dataset. The new `manifest.json` identifies this compact export; it does not claim that edited public metadata have the old archive's hashes.

## Files and fields

`train.jsonl`, `validation.jsonl` and `test.jsonl` have one video–rule pair per line. `sample_id`, `video_id`, `rule_text`, `label`, `partition`, `action_block_id`, `scene_component_id`, `video_path` and `video_sha256` identify the evaluation unit. Optional source fields retain original label, zero-based CSV row, source rule column, dataset and source split. `classification_human_reviewed` and `label_origin` describe annotation provenance. Group and review fields are metadata, never model inputs.

`videos.jsonl` has one record per video and public source URLs. `video_path` is relative to a separately supplied media directory, normally `data/media`. Commons URLs point to the original media: apply the recorded temporal window before use. The full spatial frame is retained and audio is omitted. All excerpts from the same source remain in its assigned scene and partition.

`manifest.json` includes file hashes and aggregate counts. `bootstrap_blocks.json` and `bootstrap_indices.npy` preserve the reported 2,000 bootstrap draws over 22 complete test action blocks (seed 20261116). A seed mean is the mean of separately scored models; averaging probabilities first produces a different ensemble and is not a substitute.

## Obtain media

Verify without downloading:

```bash
python tools/prepare_media.py --split all --media-root data/media
```

Fetch the training videos from public source URLs, then validation or test as needed:

```bash
python tools/prepare_media.py --split train --download
python tools/prepare_media.py --split validation --download
```

Use `--limit 1` for a small download check. To populate a new directory from exact existing files named `<video_id>.mp4`, use `--copy-from /path/to/media`. Existing mismatching files are not overwritten. Downloads are checked against the recorded hashes before installation. URLs can change; a missing source is an acquisition failure, not a reason to substitute a different video.

The two Commons excerpts require FFmpeg with libx264. The tool applies the recorded conversion recipe and checks the final hash. Encoder builds can produce different container bytes; a hash mismatch fails explicitly. Exact archived clips or the original encoder build are needed for byte-identical reconstruction. Timestamp maps document the intended frames and do not silently relax this check.

Training and model selection use train/validation only. The released test labels support reproduction of the finished evaluation; tuning a new method on them would change its held-out status.
