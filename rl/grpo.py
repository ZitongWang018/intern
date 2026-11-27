import torch

from completion_mask import response_mean
from entropy_kl import sampled_k3
from grpo_advantage import group_advantages
from importance_sampling import importance_ratio
from ppo import clipped_policy_terms


def grpo_loss(new, old, ref, rewards, mask, clip=0.2, beta=0.04):
    """Log-probs and mask [B, G, T], rewards [B, G]."""
    new = new.masked_fill(~mask, 0)
    old = old.masked_fill(~mask, 0)
    ref = ref.detach().masked_fill(~mask, 0)
    advantages = group_advantages(rewards).unsqueeze(-1)
    ratio = importance_ratio(new, old)
    policy_terms = clipped_policy_terms(ratio, advantages, clip, clip)
    return response_mean(policy_terms + beta * sampled_k3(new, ref), mask)


if __name__ == "__main__":
    new = torch.full((1, 2, 2), -1.0, requires_grad=True)
    old = new.detach().clone().requires_grad_()
    ref = old.detach().clone().requires_grad_()
    rewards = torch.tensor([[0.0, 1.0]])
    mask = torch.tensor([[[True, True], [True, False]]])
    loss = grpo_loss(new, old, ref, rewards, mask)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(0.0))
    torch.testing.assert_close(new.grad, torch.tensor([[[0.25, 0.25], [-0.5, 0.0]]]))
    assert old.grad is None and ref.grad is None
    print("GRPO token gradients:", new.grad.tolist())
