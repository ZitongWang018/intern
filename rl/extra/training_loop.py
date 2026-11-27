import torch

from _core_path import add_core_path

add_core_path()

from gae import gae
from grpo import GRPO
from ppo import PPO
from ppo_reward import ppo_rewards
from ppo_value import value_loss


def ppo_update(policy, value, ref, optimizer, epochs=2):
    ppo = PPO()
    # A two-action bandit. Action 1 earns 1 and the episode ends after one action.
    with torch.no_grad():
        rollout = policy.log_softmax(-1)
        actions = torch.multinomial(rollout.exp(), 8, replacement=True)
        old = rollout[actions]
        mask = torch.ones_like(actions, dtype=torch.bool)
        rewards = ppo_rewards(old[:, None], ref[actions, None], actions.float(), mask[:, None])
        values = value.expand(1, actions.numel())
        advantages, targets = gae(rewards.T, values, torch.zeros_like(values), mask[None], ~mask[None])
    for _ in range(epochs):
        for batch in torch.randperm(actions.numel()).split(4):
            current = policy.log_softmax(-1)[actions[batch]]
            actor = ppo.policy_loss(advantages[0, batch], current, old[batch], mask[batch])
            critic = value_loss(value.expand_as(current), targets[0, batch], mask[batch])
            optimizer.zero_grad()
            (actor + critic).backward()
            optimizer.step()


def grpo_update(policy, ref, optimizer, epochs=2):
    grpo = GRPO(group_size=4, kl_coef=0.04, eps=1e-6)
    with torch.no_grad():
        rollout = policy.log_softmax(-1)
        actions = torch.multinomial(rollout.exp(), 8, replacement=True).reshape(2, 4, 1)
        old, reference = rollout[actions], ref[actions]
        rewards = actions.squeeze(-1).float()
        mask = torch.ones_like(actions, dtype=torch.bool)
    for _ in range(epochs):
        # Keep the completions for a prompt together in each minibatch.
        for group in torch.randperm(len(actions)).split(1):
            current = policy.log_softmax(-1)[actions[group]]
            # The upstream implementation takes rewards [N] and log-probs/mask [N, T].
            loss = grpo.total_loss(
                rewards[group].flatten(),
                current.flatten(0, 1),
                old[group].flatten(0, 1),
                reference[group].flatten(0, 1),
                mask[group].flatten(0, 1),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


if __name__ == "__main__":
    for method in ("PPO", "GRPO"):
        torch.manual_seed(0)
        policy = torch.nn.Parameter(torch.zeros(2))
        ref = policy.detach().log_softmax(-1)
        if method == "PPO":
            value = torch.nn.Parameter(torch.tensor(0.0))
            optimizer = torch.optim.SGD([policy, value], lr=0.1)
            ppo_update(policy, value, ref, optimizer)
            assert value.item() > 0
        else:
            optimizer = torch.optim.SGD([policy], lr=0.1)
            grpo_update(policy, ref, optimizer)
        probability = policy.softmax(-1)[1].item()
        assert probability > 0.5
        print(f"{method}: good-action probability 0.5 -> {probability:.3f}")
