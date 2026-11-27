import torch

from _core_path import add_core_path
from _ppo_clip import clipped_policy_terms

add_core_path()

from completion_mask import masked_mean
from grpo_advantage import group_advantages


def sequence_ratio(new, old, mask):
    return masked_mean(new - old.detach(), mask, dim=-1).exp()


def gspo_loss(new, old, rewards, mask, clip=0.2):
    ratio = sequence_ratio(new, old, mask)
    terms = clipped_policy_terms(ratio, group_advantages(rewards), clip, clip)
    return masked_mean(terms, mask.any(-1))


if __name__ == "__main__":
    old = torch.full((1, 2, 2), -2.0)
    new = old + torch.tensor([[[2.0, 0.5], [1.5, 1.0]]]).log()
    mask = torch.tensor([[[True, True], [True, False]]])
    rewards = torch.tensor([[0.0, 1.0]])
    ratios = sequence_ratio(new, old, mask)
    loss = gspo_loss(new, old, rewards, mask)
    torch.testing.assert_close(ratios, torch.tensor([[1.0, 1.5]]))
    torch.testing.assert_close(loss, torch.tensor(-0.1))
    print("Sequence ratios and GSPO loss:", ratios.tolist(), loss.item())
