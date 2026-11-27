import torch


def action_values(transitions, rewards, values, gamma):
    """transitions [S, A, S], expected immediate rewards [S, A]."""
    return rewards + gamma * (transitions @ values)


def policy_evaluation(transitions, rewards, policy, gamma=0.9, tol=1e-6):
    values = torch.zeros_like(rewards[:, 0])
    while True:
        updated = (policy * action_values(transitions, rewards, values, gamma)).sum(-1)
        if (updated - values).abs().max() < tol:
            return updated
        values = updated


def policy_iteration(transitions, rewards, gamma=0.9):
    policy = torch.full_like(rewards, 1 / rewards.size(-1))
    while True:
        values = policy_evaluation(transitions, rewards, policy, gamma)
        greedy = action_values(transitions, rewards, values, gamma).argmax(-1)
        updated = torch.zeros_like(policy).scatter_(1, greedy[:, None], 1)
        if torch.equal(updated, policy):
            return values, greedy
        policy = updated


def value_iteration(transitions, rewards, gamma=0.9, tol=1e-6):
    values = torch.zeros_like(rewards[:, 0])
    while True:
        updated, greedy = action_values(transitions, rewards, values, gamma).max(-1)
        if (updated - values).abs().max() < tol:
            return updated, greedy
        values = updated


if __name__ == "__main__":
    # State 0 can stay for reward 1 or exit for reward 1.5. State 1 is absorbing.
    transitions = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]]])
    rewards = torch.tensor([[1.0, 1.5], [0.0, 0.0]])
    exit_policy = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    torch.testing.assert_close(policy_evaluation(transitions, rewards, exit_policy, 0.5), torch.tensor([1.5, 0.0]))
    for solve in (policy_iteration, value_iteration):
        values, greedy = solve(transitions, rewards, 0.5)
        torch.testing.assert_close(values, torch.tensor([2.0, 0.0]))
        assert greedy.tolist() == [0, 0]
    print("Optimal values:", values.tolist())
