import math

import torch


def entropy(logits):
    # 有限 logits [..., V]，沿词表轴 V 求 log p = z - logsumexp(z)，输出同形。
    log_p = logits.log_softmax(-1)
    # exp 还原概率并逐项相乘，[..., V] -> sum(-1) [...]。
    # H(p) = -Σ_v p_v * log p_v。
    return -(log_p.exp() * log_p).sum(-1)


def exact_kl(p_logits, q_logits):
    """全词表 KL(p || q)，两个 logits 均为有限值，形状为 [..., V]。"""
    # p 在词表轴归一化，log p = z_p - logsumexp(z_p)，形状 [..., V] 不变。
    log_p = p_logits.log_softmax(-1)
    # q 独立在同一个轴归一化，log q 的形状也是 [..., V]。
    log_q = q_logits.log_softmax(-1)
    # D_KL(p || q) = Σ_v p_v * (log p_v - log q_v)，去掉词表轴得到 [...]。
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def sampled_k3(p_log_prob, q_log_prob):
    # 两个输入均为实际选中 token 的 log-prob，例如形状 [B, T]。
    # ℓ = log q(a) - log p(a) = log(q(a) / p(a))，形状不变。
    log_ratio = q_log_prob - p_log_prob
    # k3 = exp(ℓ) - 1 - ℓ，逐元素输出同形。expm1 在 ℓ 接近 0 时更精确。
    return log_ratio.expm1() - log_ratio


def sampled_kl(p_log_prob, q_log_prob):
    """输入同形，返回三份同形的单样本估计。a 从 p 采样时，k2 是有偏近似。"""
    # d = log p(a) - log q(a)，例如 [B, T]。
    diff = p_log_prob - q_log_prob
    # k1 = d，k2 = d²/2，k3 = exp(-d) + d - 1。返回的各项均为 [B, T]。
    # p 和 q 同支撑且 a ~ p 时，E_p[k1] = E_p[k3] = D_KL(p || q)。
    return diff, 0.5 * diff.square(), sampled_k3(p_log_prob, q_log_prob)


if __name__ == "__main__":
    # 演示分布 p 的两个动作，形状 [2]。
    p = torch.tensor([0.75, 0.25])
    # [2] 的均匀参考分布 q。
    q = torch.tensor([0.5, 0.5])
    # 手算 KL(p || q) 标量，两个概率比分别为 1.5 和 0.5。
    expected = torch.tensor(0.75 * math.log(1.5) + 0.25 * math.log(0.5))
    # log(q) 可当作 logits。[2] -> 标量，均匀二项分布的熵是 log 2。
    torch.testing.assert_close(entropy(q.log()), torch.tensor(math.log(2)))
    # 两份 [2] 的 log 概率作为 logits，沿词表轴求精确 KL 标量。
    torch.testing.assert_close(exact_kl(p.log(), q.log()), expected)
    # 枚举两个可能动作，三种估计各返回 [2]。
    k1, k2, k3 = sampled_kl(p.log(), q.log())
    # E_p[k1] = Σ_a p(a) * k1(a)，[2] -> 标量，应等于精确 KL。
    torch.testing.assert_close((p * k1).sum(), expected)
    # E_p[k3] = Σ_a p(a) * k3(a)，[2] -> 标量，也应等于精确 KL。
    torch.testing.assert_close((p * k3).sum(), expected)
    # all 将 [2] 的非负性检查化为标量。E_p[k2] 在这个例子中不同于真值。
    assert (k3 >= 0).all() and not torch.isclose((p * k2).sum(), expected)
    # 各估计乘 p 后沿动作轴求和，[2] -> 标量，和精确 KL 一起打印。
    print("Exact KL and expected k1, k2, k3:", expected.item(), *((p * k).sum().item() for k in (k1, k2, k3)))
