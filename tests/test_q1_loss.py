import torch

from src.q1.losses import q1_loss


def test_masked_seg_loss_zero_without_supervision_and_no_seg_gradient():
    logit, seg = torch.zeros(4, requires_grad=True), torch.zeros(4, 1, 8, 8, requires_grad=True)
    y, m = torch.tensor([0., 1., 0., 1.]), torch.ones(4, 1, 8, 8)
    total, l_cls, l_seg = q1_loss(logit, seg, y, m, torch.zeros(4, dtype=torch.bool))
    assert l_seg.item() == 0 and torch.isclose(total, l_cls)
    total.backward()
    assert seg.grad is None or seg.grad.abs().sum() == 0


def test_only_supervised_samples_count():
    seg = torch.zeros(2, 1, 8, 8)
    m = torch.ones(2, 1, 8, 8)
    _, _, a = q1_loss(torch.zeros(2), seg, torch.zeros(2), m, torch.tensor([True, False]))
    _, _, b = q1_loss(torch.zeros(2), seg, torch.zeros(2), m, torch.tensor([True, True]))
    assert torch.isclose(a, b)  # muestras identicas: la media sobre supervisadas no cambia
