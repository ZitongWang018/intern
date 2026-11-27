import torch

from completion_mask import masked_mean
from entropy_kl import entropy


def value_loss(values, targets, mask, old_values=None, clip=0.2):
    targets = targets.detach()
    squared_error = (values - targets).square()
    if old_values is not None:
        old_values = old_values.detach()
        clipped = old_values + (values - old_values).clamp(-clip, clip)
        squared_error = torch.maximum(squared_error, (clipped - targets).square())
    return 0.5 * masked_mean(squared_error, mask)


def entropy_bonus(logits, mask):
    return masked_mean(entropy(logits), mask)


if __name__ == "__main__":
    values = torch.tensor([1.0, 9.0], requires_grad=True)
    old = torch.zeros(2, requires_grad=True)
    targets = torch.tensor([1.0, -9.0], requires_grad=True)
    mask = torch.tensor([True, False])
    loss = value_loss(values, targets, mask, old)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(0.32))
    torch.testing.assert_close(values.grad, torch.zeros(2))
    torch.testing.assert_close(entropy_bonus(torch.zeros(2, 2), mask), torch.tensor(2.0).log())
    assert targets.grad is None and old.grad is None
    print("Clipped value loss:", loss.item())
