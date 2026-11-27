# 公式与默认参数参考 llm-scratch-code 的 post_training/dpo.py。
import torch.nn.functional as F


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, chosen_mask, rejected_mask, beta=0.1):
    """chosen 两份是 [B,T_c]，rejected 两份是 [B,T_r]，mask 与各自形状一致。"""
    # token log-prob 乘 0/1 mask 仍是 [B,T_c]。sum(-1) 去掉 token 轴，得到 [B] 的 log π(y+|x)。
    chosen_score = (chosen * chosen_mask).sum(dim=-1)
    # 同样沿末轴求和，[B,T_r] -> [B] 的 log π(y-|x)。
    rejected_score = (rejected * rejected_mask).sum(dim=-1)
    # 固定参考策略沿用 chosen mask，[B,T_c] -> [B] 的 log π_ref(y+|x)。
    ref_chosen_score = (ref_chosen * chosen_mask).sum(dim=-1)
    # 固定参考策略沿用 rejected mask，[B,T_r] -> [B] 的 log π_ref(y-|x)。
    ref_rejected_score = (ref_rejected * rejected_mask).sum(dim=-1)

    # 两份 [B] 做差。u=log π(y+|x)-log π(y-|x)。
    policy_ratio = chosen_score - rejected_score
    # u_ref=log π_ref(y+|x)-log π_ref(y-|x)，形状 [B]。ref 由调用方冻结。
    ref_ratio = ref_chosen_score - ref_rejected_score
    # z=β*(u-u_ref)。标量 β 广播到 [B]，得到每对样本一个偏好 logit。
    logits = beta * (policy_ratio - ref_ratio)
    # F.logsigmoid(z) 稳定地逐元素算 log σ(z)。L=-mean(log σ(z))，[B] -> 标量。
    return -F.logsigmoid(logits).mean()


if __name__ == "__main__":
    import math

    import torch

    # 一对回答，chosen 有 2 个有效 token，rejected 有 1 个。四份 log-prob 都是 [1,2]。
    chosen = torch.tensor([[0.75, 0.5]]).log().requires_grad_()
    rejected = torch.tensor([[0.25, 0.5]]).log().requires_grad_()
    # reference 的 token 概率都是 1/2，直接构造无梯度的两个 [1,2] 张量。
    ref_chosen = torch.full((1, 2), math.log(0.5))
    ref_rejected = torch.full((1, 2), math.log(0.5))
    # 两份 [1,2] 的 mask，rejected 最后一项是 padding。
    chosen_mask = torch.tensor([[True, True]])
    rejected_mask = torch.tensor([[True, False]])
    # 序列级概率比为 0.375/0.25 和 0.25/0.5。校正后 exp(Δ)=3，β=1。
    loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, chosen_mask, rejected_mask, beta=1.0)
    # [1] 的偏好分数聚合成标量，预期为 -log σ(log 3) = -log 0.75。
    torch.testing.assert_close(loss, torch.tensor(-math.log(0.75)))
    # 梯度保持 [1,2]。选中回答的梯度为 -0.25，拒绝回答的有效位符号相反。
    loss.backward()
    torch.testing.assert_close(chosen.grad, torch.tensor([[-0.25, -0.25]]))
    torch.testing.assert_close(rejected.grad, torch.tensor([[0.25, 0.0]]))
    print("DPO loss:", loss.item())
