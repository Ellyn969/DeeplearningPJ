# Third-party sources and attribution

The repository's MIT license covers its original code and documentation.
Upstream code, model weights, videos, and source annotations retain their own
licenses. The release contains no model weights or video files.

## VideoPhy-2 and AutoEval

The primary source is [VideoPhy-2](https://github.com/Hritikbansal/videophy/tree/main/VIDEOPHY2).
The upstream repository declares the [MIT license](https://github.com/Hritikbansal/videophy/blob/main/LICENSE),
copyright 2024 Hritikbansal. A copy is retained in
[licenses/VIDEOPHY-MIT.txt](../licenses/VIDEOPHY-MIT.txt) for attribution.
The AutoEval adapters use an independently obtained upstream checkout; this
release does not vendor its model implementation.

The [training dataset card](https://huggingface.co/datasets/videophysics/videophy2_train)
and [test dataset card](https://huggingface.co/datasets/videophysics/videophy2_test)
declare MIT. Source video URLs and identifiers are retained in the final
manifests so users can obtain media from their original providers. The final
labels, split assignments, and added propositions are this project's derived
annotations; they should not be represented as unmodified official annotations.

## Two supplemental training clips

These two clips are training supplements. Their source files are not included
in this repository. Each file page credits its creator and specifies
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

| Source | Creator | Excerpt used | Modification |
| --- | --- | --- | --- |
| [Sirup-Mix-Versuch (Wasser in Sirup)](https://commons.wikimedia.org/wiki/File:Sirup-Mix-Versuch_(Wasser_in_Sirup).webm) | Rhetos | 17–23 seconds | Temporal crop and MP4 encoding |
| [Pouring water in a bowl](https://commons.wikimedia.org/wiki/File:Pouring_water_in_a_bowl.ogv) | Vamsee1987 | 0–6 seconds | Temporal crop and MP4 encoding |

When distributing either excerpt or adapted frames, retain the creator,
source-page link and license link, identify the changes, and apply the source
share-alike terms. The MIT license for project code does not relicense these
videos. No CLEVRER candidates are included in the final training set.

## Pretrained models and software dependencies

Obtain model weights separately from their publishers. The experiment
configurations specify the model identities; downloading a dependency does not
change its license.

| Component | Publisher / source |
| --- | --- |
| VideoMAE backbone | [MCG-NJU/videomae-base-finetuned-kinetics](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) |
| MiniLM text encoder | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Qwen3-VL-4B | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| VideoPhy AutoEval initialization | [videophysics/videocon_physics](https://huggingface.co/videophysics/videocon_physics) and [upstream implementation](https://github.com/Hritikbansal/videophy) |
| PyTorch, Transformers, PEFT and supporting packages | Installed through the corresponding requirements files; their distributions retain their license notices |

Source license declarations and the two Commons attribution records were checked
on 2026-12-12. This inventory distinguishes project code from external assets;
it does not grant rights beyond the publishers' terms.
