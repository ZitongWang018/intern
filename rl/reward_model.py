import math

import torch
import torch.nn.functional as F


def reward_model_loss(chosen_scores, rejected_scores):
    return -F.logsigmoid(chosen_scores - rejected_scores).mean()


if __name__ == "__main__":
    chosen = torch.tensor([math.log(3)], requires_grad=True)
    rejected = torch.tensor([0.0], requires_grad=True)
    loss = reward_model_loss(chosen, rejected)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(-math.log(0.75)))
    torch.testing.assert_close(chosen.grad, torch.tensor([-0.25]))
    torch.testing.assert_close(rejected.grad, torch.tensor([0.25]))
    print("Reward model loss:", loss.item())
