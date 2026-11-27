import math

import torch

from _core_path import add_core_path

add_core_path()

from completion_mask import masked_mean
from grpo_advantage import group_advantages


@torch.no_grad()
def rollout_diagnostics(recomputed, stored, rewards, mask, clip=0.2):
    """Compare the same actions under the same policy snapshot before updating."""
    log_ratio = (recomputed - stored).masked_fill(~mask, 0)
    ratio = log_ratio.exp()
    outside = (ratio < 1 - clip) | (ratio > 1 + clip)
    zero_groups = (group_advantages(rewards) == 0).all(-1)
    return log_ratio.abs().amax(), masked_mean(ratio, mask), masked_mean(outside, mask), zero_groups


if __name__ == "__main__":
    saved = torch.full((2, 2, 1), -1.0)
    recomputed = saved + torch.tensor([[[0.0], [math.log(1.5)]], [[0.0], [100.0]]])
    mask = torch.tensor([[[True], [True]], [[True], [False]]])
    rewards = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    max_error, mean_ratio, fraction, zero_groups = rollout_diagnostics(recomputed, saved, rewards, mask)
    torch.testing.assert_close(max_error, torch.tensor(math.log(1.5)))
    torch.testing.assert_close(mean_ratio, torch.tensor(3.5 / 3))
    torch.testing.assert_close(fraction, torch.tensor(1 / 3))
    assert zero_groups.tolist() == [False, True]
    print("Log-prob error, mean ratio, outside clip, zero-signal groups:",
          max_error.item(), mean_ratio.item(), fraction.item(), zero_groups.tolist())
