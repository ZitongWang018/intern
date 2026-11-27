# Adapted from the DPO authors' trainers.py (Apache-2.0).
# https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py
# Changes: standard DPO only, frozen reference, mean reduction, executable example.
# License: licenses/dpo-APACHE-2.0.txt
import math

import torch
import torch.nn.functional as F

from log_probs import sequence_log_probs


def dpo_loss(policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps, beta=0.1):
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps
    logits = pi_logratios - ref_logratios.detach()
    return -F.logsigmoid(beta * logits).mean()


if __name__ == "__main__":
    ids = torch.tensor([[0, 1], [0, 0]])  # Same prompt, chosen then rejected.
    mask = torch.ones(2, 1, dtype=torch.bool)
    logits = torch.tensor([[[1.0, 3.0], [1.0, 1.0]]] * 2).log().requires_grad_()
    ref_logits = torch.zeros_like(logits, requires_grad=True)
    chosen, rejected = sequence_log_probs(logits, ids, mask).split(1)
    ref_chosen, ref_rejected = sequence_log_probs(ref_logits, ids, mask).split(1)
    loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=1.0)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(-math.log(0.75)))
    assert logits.grad[0, 0, 1] < 0 < logits.grad[1, 0, 0]
    assert ref_logits.grad is None
    print("DPO loss:", loss.item())
