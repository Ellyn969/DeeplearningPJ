import pytest
import torch

q = pytest.importorskip("videorule.qwen.model", exc_type=ImportError)
t = pytest.importorskip("videorule.qwen.training", exc_type=ImportError)


def test_real_tail_denominator_and_schedule():
    x = torch.tensor([[2.0, -0.1, 0.4]] * 9, requires_grad=True)
    y = torch.tensor([0, 1, 1] * 3)
    w = q.class_weights()
    terms = torch.nn.functional.cross_entropy(x, y, reduction="none") * w[y]
    torch.testing.assert_close(q.weighted_loss(x, y, w, 9), terms.sum() / 9)
    assert not torch.isclose(terms.sum() / 9, terms.sum() / w[y].sum())
    assert t.lr_factor(123, 1240, 0.1) == 1 and t.lr_factor(1239, 1240, 0.1) == 0
    assert len(t.order_for_epoch(1977, 20261140, 0)[-9:]) == 9


def test_lora_zero_initialization_and_trainable_precision():
    torch.manual_seed(5)
    base = torch.nn.Linear(7, 5)
    model = q.LoRALinear(base, "language_model.layers.0.self_attn.q_proj", 20261130)
    x = torch.randn(3, 7)
    torch.testing.assert_close(model(x), base(x), atol=0, rtol=0)
    model(x).sum().backward()
    assert model.lora_B.grad.abs().sum() > 0
    assert all(not p.requires_grad for p in base.parameters())
    assert model.lora_A.dtype == model.lora_B.dtype == torch.float32
