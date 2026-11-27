import math

import torch


def entropy(logits):
    log_p = logits.log_softmax(-1)
    return -(log_p.exp() * log_p).sum(-1)


def exact_kl(p_logits, q_logits):
    """KL(p || q) over the vocabulary, for finite logits."""
    log_p = p_logits.log_softmax(-1)
    log_q = q_logits.log_softmax(-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def sampled_k3(p_log_prob, q_log_prob):
    log_ratio = q_log_prob - p_log_prob
    return log_ratio.expm1() - log_ratio


def sampled_kl(p_log_prob, q_log_prob):
    """k1, k2, k3 for tokens sampled from p. k2 is a biased approximation."""
    diff = p_log_prob - q_log_prob
    return diff, 0.5 * diff.square(), sampled_k3(p_log_prob, q_log_prob)


if __name__ == "__main__":
    p = torch.tensor([0.75, 0.25])
    q = torch.tensor([0.5, 0.5])
    expected = torch.tensor(0.75 * math.log(1.5) + 0.25 * math.log(0.5))
    torch.testing.assert_close(entropy(q.log()), torch.tensor(math.log(2)))
    torch.testing.assert_close(exact_kl(p.log(), q.log()), expected)
    k1, k2, k3 = sampled_kl(p.log(), q.log())
    torch.testing.assert_close((p * k1).sum(), expected)
    torch.testing.assert_close((p * k3).sum(), expected)
    assert (k3 >= 0).all() and not torch.isclose((p * k2).sum(), expected)
    print("Exact KL and expected k1, k2, k3:", expected.item(), *((p * k).sum().item() for k in (k1, k2, k3)))
