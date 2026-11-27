from collections import deque
from random import Random

import torch
import torch.nn.functional as F


def replay_batch(buffer, batch_size, rng):
    transitions = rng.sample(list(buffer), batch_size)
    return tuple(torch.stack(column) for column in zip(*transitions))


def dqn_loss(online, target, batch, gamma=0.99, double=False):
    states, actions, rewards, next_states, terminated = batch
    q = online(states).gather(1, actions[:, None]).squeeze(1)
    with torch.no_grad():
        next_q = target(next_states)
        if double:
            actions = online(next_states).argmax(1, keepdim=True)
            bootstrap = next_q.gather(1, actions).squeeze(1)
        else:
            bootstrap = next_q.max(1).values
        td_target = rewards + gamma * bootstrap.masked_fill(terminated, 0)
    return F.smooth_l1_loss(q, td_target)


if __name__ == "__main__":
    online = torch.nn.Linear(2, 2, bias=False)
    target = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        online.weight.copy_(torch.tensor([[0.0, 3.0], [0.0, 1.0]]))
        target.weight.copy_(torch.tensor([[0.0, 2.0], [0.0, 6.0]]))
    state, next_state = torch.eye(2)
    buffer = deque([(state, torch.tensor(0), torch.tensor(1.0), next_state, torch.tensor(False))], maxlen=10)
    batch = replay_batch(buffer, 1, Random(0))
    vanilla = dqn_loss(online, target, batch, gamma=0.5)
    double = dqn_loss(online, target, batch, gamma=0.5, double=True)
    torch.testing.assert_close(vanilla, torch.tensor(3.5))  # Huber(0, 4)
    torch.testing.assert_close(double, torch.tensor(1.5))   # Huber(0, 2)
    double.backward()
    assert online.weight.grad is not None and target.weight.grad is None
    print("DQN and Double DQN loss:", vanilla.item(), double.item())
