import torch


def reinforce_loss(log_probs, returns, baseline=0.0):
    advantages = (returns - baseline).detach()
    return -(log_probs * advantages).mean()


if __name__ == "__main__":
    logits = torch.zeros(2, 2, requires_grad=True)
    actions = torch.tensor([[0], [0]])
    log_probs = logits.log_softmax(-1).gather(-1, actions).squeeze(-1)
    baseline = torch.tensor([1.0, 1.0], requires_grad=True)
    loss = reinforce_loss(log_probs, torch.tensor([2.0, 0.0]), baseline)
    loss.backward()
    torch.testing.assert_close(logits.grad[:, 0], torch.tensor([-0.25, 0.25]))
    assert baseline.grad is None
    print("Chosen-action gradients:", logits.grad[:, 0].tolist())
