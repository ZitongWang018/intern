import torch

from completion_mask import masked_mean
from entropy_kl import entropy


def value_loss(values, targets, mask, old_values=None, clip=0.2):
    """values、targets、mask、可选的 old_values 同形，例如 [B, T]。"""
    # 固定回归目标 V_target，detach 不改变形状。
    targets = targets.detach()
    # 逐位置误差 e_t = (V_t - V_target,t)²，形状 [B, T]。
    squared_error = (values - targets).square()
    # 提供旧估值时启用 PPO value clipping。
    if old_values is not None:
        # 旧估值来自采样时的 critic，更新时固定，形状 [B, T]。
        old_values = old_values.detach()
        # V_clip,t = V_old,t + clip(V_t - V_old,t, -ε, ε)，形状 [B, T]。
        clipped = old_values + (values - old_values).clamp(-clip, clip)
        # 逐位置取较大的误差 max(e_t, (V_clip,t - V_target,t)²)，形状 [B, T]。
        squared_error = torch.maximum(squared_error, (clipped - targets).square())
    # L_value = 0.5 * Σ_valid e_t / N_valid，[B, T] -> 标量。
    return 0.5 * masked_mean(squared_error, mask)


def entropy_bonus(logits, mask):
    # logits [B, T, V] -> 词表熵 [B, T] -> 有效 token 平均标量。
    # H_bonus = Σ_valid H(π_t) / N_valid。最小化总 loss 时用 -c_H * H_bonus。
    return masked_mean(entropy(logits), mask)


if __name__ == "__main__":
    # [2] 的新估值，第一项从旧值 0 一次变到 1。
    values = torch.tensor([1.0, 9.0], requires_grad=True)
    # [2] 的旧估值，开启梯度用于验证 detach。
    old = torch.zeros(2, requires_grad=True)
    # [2] 的目标估值，同样检查其没有梯度。
    targets = torch.tensor([1.0, -9.0], requires_grad=True)
    # [2]，仅第一项有效。
    mask = torch.tensor([True, False])
    # [2] -> 标量。V_clip=0.2，loss=0.5 * max(0², (0.2 - 1)²)=0.32。
    loss = value_loss(values, targets, mask, old)
    # 反传得到 [2] 的 values 梯度。
    loss.backward()
    # 验证 clipped value loss 取到了较大的误差。
    torch.testing.assert_close(loss, torch.tensor(0.32))
    # 第一项卡在 clip 上界，第二项被 mask，所以两项梯度均为 0。
    torch.testing.assert_close(values.grad, torch.zeros(2))
    # logits [2, 2] -> 每位置 H [2] -> 标量 log 2，掩码保留第一个位置。
    torch.testing.assert_close(entropy_bonus(torch.zeros(2, 2), mask), torch.tensor(2.0).log())
    # 回归目标与旧 critic 的估值均不参与反传。
    assert targets.grad is None and old.grad is None
    # 把零维 loss 张量转换为 Python 标量打印。
    print("Clipped value loss:", loss.item())
