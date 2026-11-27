import math

import torch

from _core_path import add_core_path
from _ppo_clip import clipped_policy_terms

add_core_path()

from completion_mask import masked_mean
from grpo_advantage import group_advantages
from importance_sampling import importance_ratio


def mixed_reward_groups(binary_rewards):
    correct = binary_rewards.bool()
    return correct.any(-1) & (~correct).any(-1)


def dapo_loss(new, old, binary_rewards, mask, clip_low=0.2, clip_high=0.28):
    """Filter groups in the candidate batch. A trainer can resample to refill it."""
    mask = mask & mixed_reward_groups(binary_rewards)[:, None, None]
    new, old = new.masked_fill(~mask, 0), old.masked_fill(~mask, 0)
    ratio = importance_ratio(new, old)
    advantages = group_advantages(binary_rewards.float())[:, :, None]
    return masked_mean(clipped_policy_terms(ratio, advantages, clip_low, clip_high), mask)


if __name__ == "__main__":
    rewards = torch.tensor([[0, 1], [1, 1], [0, 0]])
    old = torch.full((3, 2, 2), -1.0)
    new = old.clone()
    new[0, 1, 0] += math.log(1.5)
    new.requires_grad_()
    mask = torch.ones_like(new, dtype=torch.bool)
    mask[0, 1, 1] = False
    loss = dapo_loss(new, old, rewards, mask)
    loss.backward()
    assert mixed_reward_groups(rewards).tolist() == [True, False, False]
    torch.testing.assert_close(loss, torch.tensor((2 - 1.28) / 3))
    assert new.grad[0, 1, 0] == 0 and new.grad[1:].count_nonzero() == 0
    print("DAPO token-averaged loss:", loss.item())
