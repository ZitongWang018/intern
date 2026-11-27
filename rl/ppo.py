import torch

from completion_mask import masked_mean
from importance_sampling import importance_ratio


def clipped_policy_terms(ratio, advantages, clip_low=0.2, clip_high=0.2):
    advantages = advantages.detach()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip_low, 1 + clip_high) * advantages
    return -torch.minimum(unclipped, clipped)


def ppo_loss(new_log_probs, old_log_probs, advantages, mask, clip=0.2):
    # Clear padding before exp so extreme masked log-ratios cannot affect gradients.
    ratio = importance_ratio(new_log_probs.masked_fill(~mask, 0), old_log_probs.masked_fill(~mask, 0))
    return masked_mean(clipped_policy_terms(ratio, advantages, clip, clip), mask)


if __name__ == "__main__":
    old = torch.tensor([0.4, 0.5, 0.4, 0.5, 0.5]).log().requires_grad_()
    new = torch.tensor([0.6, 0.25, 0.6, 0.25, 0.5]).log().requires_grad_()
    advantages = torch.tensor([1.0, -1.0, -1.0, 1.0, 500.0])
    mask = torch.tensor([True, True, True, True, False])
    loss = ppo_loss(new, old, advantages, mask)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(0.15))
    torch.testing.assert_close(new.grad, torch.tensor([0.0, 0.0, 0.375, -0.125, 0.0]))
    assert old.grad is None
    print("PPO loss and gradients:", loss.item(), new.grad.tolist())
