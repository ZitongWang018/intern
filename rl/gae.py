import torch


@torch.no_grad()
def gae(rewards, values, next_values, terminated, truncated, gamma=0.99, lam=0.95):
    """[T, B]. At truncation, next_values uses the final state before reset."""
    advantages = torch.zeros_like(values)
    carry = torch.zeros_like(values[0])
    for t in reversed(range(len(rewards))):
        bootstrap = next_values[t].masked_fill(terminated[t], 0)
        delta = rewards[t] + gamma * bootstrap - values[t]
        boundary = terminated[t] | truncated[t]
        carry = delta + gamma * lam * carry.masked_fill(boundary, 0)
        advantages[t] = carry
    return advantages, advantages + values


if __name__ == "__main__":
    rewards = torch.tensor([[1.0], [2.0], [10.0]])
    values = torch.tensor([[0.5], [1.0], [2.0]])
    next_values = torch.tensor([[1.0], [4.0], [99.0]])
    terminated = torch.tensor([[False], [False], [True]])
    truncated = torch.tensor([[False], [True], [False]])
    advantages, targets = gae(rewards, values, next_values, terminated, truncated, 0.5, 1.0)
    torch.testing.assert_close(advantages[:, 0], torch.tensor([2.5, 3.0, 8.0]))
    torch.testing.assert_close(targets[:, 0], torch.tensor([3.0, 4.0, 10.0]))
    print("GAE and value targets:", advantages.flatten().tolist(), targets.flatten().tolist())
