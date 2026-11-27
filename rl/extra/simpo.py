import math

import torch
import torch.nn.functional as F

from _core_path import add_core_path

add_core_path()

from completion_mask import masked_mean


def simpo_loss(chosen, rejected, chosen_mask, rejected_mask, beta=2.0, margin=0.5):
    chosen_score = masked_mean(chosen, chosen_mask, dim=-1)
    rejected_score = masked_mean(rejected, rejected_mask, dim=-1)
    return -F.logsigmoid(beta * (chosen_score - rejected_score) - margin).mean()


if __name__ == "__main__":
    chosen = torch.tensor([[-1.0, -1.0]])
    rejected = torch.tensor([[-1.5, -99.0]])
    chosen_mask = torch.tensor([[True, True]])
    rejected_mask = torch.tensor([[True, False]])
    loss = simpo_loss(chosen, rejected, chosen_mask, rejected_mask, beta=2.0, margin=1.0)
    torch.testing.assert_close(loss, torch.tensor(math.log(2)))
    print("SimPO loss at the margin:", loss.item())
