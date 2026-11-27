import torch

from _core_path import add_core_path

add_core_path()

from reinforce import reinforce_loss


@torch.no_grad()
def rloo_advantages(rewards):
    """Rewards [B, G], with G >= 2 responses per prompt."""
    group_size = rewards.size(-1)
    if group_size < 2:
        raise ValueError("RLOO needs at least two responses per prompt")
    baseline = (rewards.sum(-1, keepdim=True) - rewards) / (group_size - 1)
    return rewards - baseline


def rloo_loss(sequence_log_probs, rewards):
    return reinforce_loss(sequence_log_probs, rloo_advantages(rewards))


if __name__ == "__main__":
    rewards = torch.tensor([[0.0, 1.0, 2.0]])
    log_probs = torch.tensor([[-2.0, -1.0, -0.5]], requires_grad=True)
    torch.testing.assert_close(rloo_advantages(rewards), torch.tensor([[-1.5, 0.0, 1.5]]))
    loss = rloo_loss(log_probs, rewards)
    loss.backward()
    torch.testing.assert_close(log_probs.grad, torch.tensor([[0.5, 0.0, -0.5]]))
    print("RLOO advantages and loss:", rloo_advantages(rewards).tolist(), loss.item())
