import torch

from _core_path import add_core_path

add_core_path()

from grpo import grpo_loss
from ppo import ppo_loss
from ppo_reward import ppo_rewards


def ppo_update(policy, value, ref, optimizer, epochs=2):
    # A two-action bandit. Action 1 earns 1 and the episode ends after one action.
    with torch.no_grad():
        rollout = policy.log_softmax(-1)
        actions = torch.multinomial(rollout.exp(), 8, replacement=True)
        old, reference = rollout[actions, None], ref[actions, None]
        mask = torch.ones_like(old, dtype=torch.bool)
        rewards = ppo_rewards(old, reference, actions.float(), mask)
        # Snapshot the one-step critic values before any minibatch updates.
        old_values = value.expand_as(old).clone()
        done = torch.ones_like(old)
    for _ in range(epochs):
        for batch in torch.randperm(actions.numel()).split(4):
            current = policy.log_softmax(-1)[actions[batch], None]
            # This example puts the reference penalty in rollout rewards.
            loss = ppo_loss(
                rewards[batch], old_values[batch], value.expand_as(current),
                current, old[batch], reference[batch], done[batch], mask[batch],
                value_coef=1.0, kl_coef=0.0,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def grpo_update(policy, ref, optimizer, epochs=2):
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
            # The loss takes rewards [N] and log-probs/mask [N, T].
            loss = grpo_loss(
                rewards[group].flatten(),
                current.flatten(0, 1),
                old[group].flatten(0, 1),
                reference[group].flatten(0, 1),
                mask[group].flatten(0, 1),
                group_size=actions.size(1), beta=0.04, eps=1e-6,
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
