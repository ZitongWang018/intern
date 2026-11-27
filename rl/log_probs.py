import math

import torch

from completion_mask import completion_mask


def token_log_probs(logits, input_ids):
    """Logits [B, L, V] predict input_ids[:, 1:] at positions [:, :-1]."""
    log_probs = logits[:, :-1].log_softmax(dim=-1)
    return log_probs.gather(-1, input_ids[:, 1:, None]).squeeze(-1)


def sequence_log_probs(logits, input_ids, mask):
    return token_log_probs(logits, input_ids).masked_fill(~mask, 0).sum(-1)


if __name__ == "__main__":
    ids = torch.tensor([[0, 1, 0, 1]])
    logits = torch.tensor([[[1.0, 3.0], [4.0, 1.0], [1.0, 2.0], [1.0, 1.0]]]).log()
    mask = completion_mask(torch.ones_like(ids, dtype=torch.bool), torch.tensor([[0, 0, 1, 1]]).bool())
    token_scores = token_log_probs(logits, ids)
    seq_score = sequence_log_probs(logits, ids, mask)
    torch.testing.assert_close(token_scores.exp(), torch.tensor([[0.75, 0.8, 2 / 3]]))
    torch.testing.assert_close(seq_score, torch.tensor([math.log(0.8 * 2 / 3)]))
    print("Token probabilities and completion probability:", token_scores.exp().tolist(), seq_score.exp().tolist())
