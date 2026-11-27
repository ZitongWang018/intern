import torch


def importance_ratio(new_log_probs, old_log_probs):
    return (new_log_probs - old_log_probs.detach()).exp()


def importance_estimate(values, new_log_probs, old_log_probs):
    return (importance_ratio(new_log_probs, old_log_probs) * values).mean()


if __name__ == "__main__":
    # Behavior policy chooses either arm with probability 1/2. Use one draw of each.
    old = torch.tensor([0.5, 0.5]).log()
    new = torch.tensor([0.75, 0.25]).log()
    values = torch.tensor([4.0, 0.0])
    estimate = importance_estimate(values, new, old)
    torch.testing.assert_close(estimate, torch.tensor(3.0))
    print("Behavior mean and reweighted mean:", values.mean().item(), estimate.item())
