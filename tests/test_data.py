from collections import Counter
from videorule.data import load_dataset


def test_final_split_counts_and_labels():
    splits, _ = load_dataset()
    assert {s: len(r) for s, r in splits.items()} == {
        "train": 1977,
        "validation": 452,
        "test": 319,
    }
    assert Counter(r["label"] for r in splits["train"]) == {0: 333, 1: 1468, 2: 176}
    assert Counter(r["label"] for r in splits["test"]) == {0: 80, 1: 212, 2: 27}
    for field in ("sample_id", "video_id", "action_block_id", "scene_component_id"):
        groups = {s: {r[field] for r in rows} for s, rows in splits.items()}
        assert not groups["train"] & groups["validation"]
        assert not groups["train"] & groups["test"]
        assert not groups["validation"] & groups["test"]
