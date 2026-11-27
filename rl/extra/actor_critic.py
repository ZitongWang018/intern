import torch
import torch.nn.functional as F

from _core_path import add_core_path

add_core_path()

from reinforce import reinforce_loss


def actor_critic_loss(logits, actions, values, targets, value_coef=0.5):
    log_probs = logits.log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    actor = reinforce_loss(log_probs, targets, baseline=values)
    critic = F.mse_loss(values, targets.detach())
    return actor + value_coef * critic


if __name__ == "__main__":
    actor = torch.nn.Linear(1, 2, bias=False)
    critic = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        actor.weight.zero_()
        critic.weight.zero_()
    optimizer = torch.optim.SGD([*actor.parameters(), *critic.parameters()], lr=0.1)
    state = torch.ones(1, 1)
    loss = actor_critic_loss(actor(state), torch.tensor([1]), critic(state).squeeze(-1), torch.tensor([1.0]))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    torch.testing.assert_close(actor.weight[:, 0], torch.tensor([-0.05, 0.05]))
    torch.testing.assert_close(critic(state), torch.tensor([[0.1]]))
    print("Chosen-action probability and value:", actor(state).softmax(-1)[0, 1].item(), critic(state).item())
