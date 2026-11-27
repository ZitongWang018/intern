import torch


@torch.no_grad()
def ppo_rewards(old_log_probs, ref_log_probs, scores, mask, beta=0.1):
    """[B, T] log-probs and mask, with one scalar score per response."""
    positions = torch.arange(mask.size(-1), device=mask.device)
    last = positions.masked_fill(~mask, -1).amax(-1, keepdim=True)
    terminal = positions == last
    kl_penalty = -beta * (old_log_probs - ref_log_probs).masked_fill(~mask, 0)
    return kl_penalty + terminal * scores[:, None]


if __name__ == "__main__":
    old = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]])
    ref = torch.tensor([[-2.0, -2.0, -2.0], [-2.0, -2.0, -2.0]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    rewards = ppo_rewards(old, ref, torch.tensor([2.0, 9.0]), mask)
    torch.testing.assert_close(rewards, torch.tensor([[-0.1, 1.9, 0.0], [0.0, 0.0, 0.0]]))
    print("Token rewards:", rewards.tolist())
