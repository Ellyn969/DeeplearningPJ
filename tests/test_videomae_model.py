import pytest
import torch

from videorule.videomae_model import HierarchicalSpatialRuleHead


def inputs(batch=2, temporal=8):
    torch.manual_seed(61)
    spatial = torch.randn(batch, 2, temporal, 49, 768)
    rule = torch.randn(batch, 384)
    times = torch.arange(temporal).float()[None].repeat(batch, 1) / temporal
    duration = torch.ones(batch)
    valid = torch.ones(batch, temporal, dtype=torch.bool)
    valid[:, -2:] = False
    coverage = torch.ones(batch, temporal, 49)
    coverage[:, :, :7] = 0
    coverage[:, :, 7:14] = 0.5
    coverage[:, -2:] = 0
    return spatial, rule, times, duration, valid, coverage


def model():
    torch.set_num_threads(2)
    torch.manual_seed(721)
    return HierarchicalSpatialRuleHead(width=32, dropout=0)


def test_composition_is_normalized_in_required_class_order():
    c = torch.tensor([-100.0, -2.0, 0.0, 3.0, 100.0])
    v = torch.tensor([100.0, -1.0, 0.0, 2.0, -100.0])
    logp = HierarchicalSpatialRuleHead.compose_log_probabilities(c, v)
    assert torch.isfinite(logp).all()
    torch.testing.assert_close(logp.exp().sum(-1), torch.ones(5))
    torch.testing.assert_close(logp[:, 2].exp(), c.sigmoid())
    torch.testing.assert_close(logp[:, 0].exp(), (-c).sigmoid() * v.sigmoid())
    torch.testing.assert_close(logp[:, 1].exp(), (-c).sigmoid() * (-v).sigmoid())


def test_finite_gradients_both_branches_and_visual_keys():
    m = model()
    out, details = m(*inputs(), return_details=True)
    assert out.shape == (2, 3) and torch.isfinite(out).all()
    torch.testing.assert_close(out.exp().sum(-1), torch.ones(2))
    loss = torch.nn.functional.cross_entropy(out, torch.tensor([0, 2]))
    loss.backward()
    for branch in range(2):
        g = m.branches[branch][1].weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
        g = m.keys[branch].weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert torch.isfinite(m.queries.grad).all() and m.queries.grad.abs().sum() > 0
    torch.testing.assert_close(details["probabilities"], out.exp())


def test_predictions_depend_on_video_and_rule():
    m = model().eval()
    x = list(inputs())
    with torch.no_grad():
        before = m(*x)
        altered = x.copy()
        altered[0] = x[0].flip(-1)
        assert (m(*altered) - before).abs().max() > 1e-6
        altered = x.copy()
        altered[1] = -x[1]
        assert (m(*altered) - before).abs().max() > 1e-6


def test_padding_and_relative_time_invariance():
    m = model().eval()
    x = list(inputs())
    with torch.no_grad():
        before = m(*x)
        mask = ((x[5] == 0) | ~x[4][:, :, None])[:, None, :, :, None]
        x[0] = torch.where(mask, torch.full_like(x[0], 1000), x[0])
        x[2] = x[2].masked_fill(~x[4], 1000)
        torch.testing.assert_close(m(*x), before, atol=0, rtol=0)
        x[2], x[3] = x[2] * 4, x[3] * 4
        torch.testing.assert_close(m(*x), before, atol=0, rtol=0)


def test_actual_uneven_time_can_affect_predictions():
    m = model().eval()
    x = list(inputs())
    with torch.no_grad():
        before = m(*x)
        x[2] = x[2].square()
        assert (m(*x) - before).abs().max() > 1e-7


def test_sparse_and_constant_time_valid_inputs_with_exact_replay():
    m = model().eval()
    replay = model().eval()
    replay.load_state_dict(m.state_dict())
    x = list(inputs(batch=1, temporal=32))
    x[4][:] = False
    x[4][:, [2, 27]] = True
    x[5][:] = 1
    rng = torch.random.get_rng_state().clone()
    with torch.no_grad():
        out = m(*x)
        torch.testing.assert_close(replay(*x), out, atol=0, rtol=0)
        x[2][:] = 0
        assert torch.isfinite(m(*x)).all()
    assert out.shape == (1, 3)
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize("case", ["shape", "coverage", "valid", "duration"])
def test_invalid_input_rejected(case):
    m = model()
    x = list(inputs())
    if case == "shape":
        x[0] = x[0][:, :1]
    elif case == "coverage":
        x[5][:, 0] = 0
    elif case == "valid":
        x[4][:] = False
    else:
        x[3][:] = 0
    with pytest.raises(ValueError):
        m(*x)


def test_parameter_budget_no_frozen_text_anchor():
    m = HierarchicalSpatialRuleHead()
    assert all(p.requires_grad for p in m.parameters())
    assert sum(p.numel() for p in m.parameters()) < 448643
