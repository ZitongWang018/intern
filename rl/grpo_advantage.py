import torch


@torch.no_grad()
def group_advantages(rewards, eps=1e-6):
    """[B, G], one row per prompt. Use population std so G=1 is defined."""
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    return centered / (std + eps)


if __name__ == "__main__":
    rewards = torch.tensor([[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    advantages = group_advantages(rewards)
    torch.testing.assert_close(advantages, torch.tensor([[-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]))
    torch.testing.assert_close(group_advantages(torch.tensor([[1.0]])), torch.zeros(1, 1))
    print("Group advantages:", advantages.tolist())
