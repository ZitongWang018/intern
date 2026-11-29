import math

import torch


def entropy(logits):
    """有限 logits [..., V] -> 每个分布的熵 [...]。"""
    # log_softmax(-1) 沿词表轴算 log p = logits - logsumexp(logits)，形状不变。
    log_p = logits.log_softmax(-1)
    # exp 还原 p，sum(-1) 消掉词表轴。H(p) = -Σ_v p_v log p_v。
    return -(log_p.exp() * log_p).sum(-1)


def exact_kl(p_logits, q_logits):
    """全词表 KL(p || q)，两个 logits 均为有限值，形状为 [..., V]。"""
    # 两个分布各自在末轴归一化，得到两份 [..., V]。
    log_p, log_q = p_logits.log_softmax(-1), q_logits.log_softmax(-1)
    # KL(p || q) = Σ_v p_v (log p_v - log q_v)，用 p 加权，[..., V] -> [...]。
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def sampled_kl(p_log_prob, q_log_prob):
    """输入同一批采样 token 的 log-prob [B, T]，三份输出也都是 [B, T]。"""
    # d = log p(a) - log q(a)，直接作为 k1。square() 逐元素平方，k2 = d²/2。
    d = p_log_prob - q_log_prob
    # expm1(x) 稳定计算 exp(x)-1。k3 = exp(-d)-1+d。
    # p、q 同支撑且 a ~ p 时，k1 和 k3 的期望等于 KL(p || q)，k2 是有偏近似。
    return d, 0.5 * d.square(), (-d).expm1() + d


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
