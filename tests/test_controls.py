import torch
from videorule.videomae_model import ControlledReader
from videorule.metrics import epoch_indices, classification_metrics, state_hash


def test_common_initialization_and_null_video_invariance():
    torch.set_num_threads(2)
    states = []
    for arm in ("full", "queryoff", "mean", "null"):
        torch.manual_seed(20261230)
        model = ControlledReader(arm).eval()
        states.append(state_hash(model))
    assert len(set(states)) == 1
    rule = torch.randn(2, 384)
    rule[1] = rule[0]
    with torch.inference_mode():
        result = model(None, rule, None, None, None, None)
        changed = model(
            torch.randn(1), rule, torch.randn(1), torch.randn(1), None, None
        )
    torch.testing.assert_close(result, changed, atol=0, rtol=0)
    torch.testing.assert_close(result[0], result[1], atol=2e-7, rtol=0)


def test_paired_orders_and_metric_class_order():
    ids = list(range(1977))
    first = epoch_indices(ids, 20261230, 1)
    assert sorted(first) == ids and first == epoch_indices(ids, 20261230, 1)
    assert first != epoch_indices(ids, 20261231, 1)
    result = classification_metrics([0, 1, 2], torch.eye(3))
    assert result["macro_f1"] == 1 and result["label_order"] == [0, 1, 2]


def test_p1w_only_reads_rule_and_has_final_architecture():
    from videorule.videomae_model import TextHead

    model = TextHead().eval()
    rule = torch.randn(2, 384)
    with torch.inference_mode():
        expected = model(None, rule, None, None, None, None)
        actual = model(torch.randn(1), rule, torch.randn(1), torch.randn(1), None, None)
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    assert model.network[1].in_features == 384 and model.network[1].out_features == 128
    assert model.network[3].p == 0.1
