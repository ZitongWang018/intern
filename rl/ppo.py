import torch

from completion_mask import masked_mean
from importance_sampling import importance_ratio


def clipped_policy_terms(ratio, advantages, clip_low=0.2, clip_high=0.2):
    """ratio 可为 [B, T] 或 [B, G, T]，advantages 同形或可广播，输出与 ratio 同形。"""
    # 当前更新固定 advantage，detach 不改变形状。
    advantages = advantages.detach()
    # 未裁剪项 u_t = r_t * A_t。优势若为 [B, 1]，这里广播到 [B, T]。
    unclipped = ratio * advantages
    # 裁剪项 c_t = clip(r_t, 1 - ε_low, 1 + ε_high) * A_t，形状同 u_t。
    clipped = ratio.clamp(1 - clip_low, 1 + clip_high) * advantages
    # PPO 最大化 min(u_t, c_t)，所以逐项 loss 是 -min(u_t, c_t)，维度不变。
    # A_t > 0 且 r_t > 1+ε_high 时选上界，A_t < 0 且 r_t < 1-ε_low 时选下界。
    return -torch.minimum(unclipped, clipped)


def ppo_loss(new_log_probs, old_log_probs, advantages, mask, clip=0.2):
    """log-probs 和 mask 同形，例如 [B, T]。最终返回标量。"""
    # 先把 padding 的两份 log-prob 置为 0，避免无效位置 exp 溢出影响梯度。
    # r_t = exp(log π_new(a_t|s_t) - log π_old(a_t|s_t))，输出与 mask 同形。
    ratio = importance_ratio(new_log_probs.masked_fill(~mask, 0), old_log_probs.masked_fill(~mask, 0))
    # L_policy = -Σ_valid min(u_t, c_t) / N_valid，[B, T] -> 标量。
    return masked_mean(clipped_policy_terms(ratio, advantages, clip, clip), mask)


if __name__ == "__main__":
    # [5] 个旧概率，显式开启梯度以确认旧策略分母被 detach。
    old = torch.tensor([0.4, 0.5, 0.4, 0.5, 0.5]).log().requires_grad_()
    # [5] 个新概率，逐项除以旧概率得到 ratio = [1.5, 0.5, 1.5, 0.5, 1.0]。
    new = torch.tensor([0.6, 0.25, 0.6, 0.25, 0.5]).log().requires_grad_()
    # [5] 个优势，前四项覆盖正负优势和高低 ratio 的组合。
    advantages = torch.tensor([1.0, -1.0, -1.0, 1.0, 500.0])
    # [5] 的有效位掩码，第五项即使优势很大也应被忽略。
    mask = torch.tensor([True, True, True, True, False])
    # ε=0.2。裁剪区间 [0.8, 1.2]，逐样本 loss [5] -> 有效均值标量。
    loss = ppo_loss(new, old, advantages, mask)
    # 反传生成 new.grad [5]。
    loss.backward()
    # 逐项取 -min 后，loss = (-1.2 + 0.8 + 1.5 - 0.5) / 4 = 0.15。
    torch.testing.assert_close(loss, torch.tensor(0.15))
    # 在未裁剪分支，∂loss/∂log π_new = -r_t * A_t / 4。裁剪或被 mask 时为 0。
    torch.testing.assert_close(new.grad, torch.tensor([0.0, 0.0, 0.375, -0.125, 0.0]))
    # 旧策略概率固定，无梯度。
    assert old.grad is None
    # 打印 loss 标量和 [5] 的梯度。
    print("PPO loss and gradients:", loss.item(), new.grad.tolist())
