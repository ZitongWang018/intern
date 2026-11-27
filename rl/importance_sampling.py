import torch


def importance_ratio(new_log_probs, old_log_probs):
    """两个输入以及输出同形，例如 [B, T]。old 来自采样策略。"""
    # 逐元素计算 w(a) = π_new(a|s) / π_old(a|s) = exp(log π_new - log π_old)。
    # old 概率是固定的采样分母，detach 后只对 new 求导。
    return (new_log_probs - old_log_probs.detach()).exp()


def importance_estimate(values, new_log_probs, old_log_probs):
    # values 与 ratio 都是 [N]。E_new[f] ≈ (1/N) * Σ_i w(a_i) f(a_i)，均值为标量。
    return (importance_ratio(new_log_probs, old_log_probs) * values).mean()


if __name__ == "__main__":
    # 演示用等频的两个样本，采样策略各选一个动作。两个 log-prob 向量均为 [2]。
    old = torch.tensor([0.5, 0.5]).log()
    # [2] 的目标策略更偏好动作 0。
    new = torch.tensor([0.75, 0.25]).log()
    # [2] 的 f(a)，两个动作分别得 4 和 0。
    values = torch.tensor([4.0, 0.0])
    # 权重为 [1.5, 0.5]，[2] 逐项重加权再平均成标量。
    estimate = importance_estimate(values, new, old)
    # (1.5 * 4 + 0.5 * 0) / 2 = 3。
    torch.testing.assert_close(estimate, torch.tensor(3.0))
    # values.mean() 将 [2] -> 标量，打印普通均值与重加权均值。
    print("Behavior mean and reweighted mean:", values.mean().item(), estimate.item())
