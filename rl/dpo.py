# 上游源文件 https://github.com/lss-1138/llm-scratch-code/blob/main/post_training/dpo.py
# 上游 blob bf5fd2289a07cdd5517c517339890518f14ed37d。以下保留原始实现，补充中文注释和末尾自测。

import torch.nn.functional as F

# DPO 处理一批离线偏好对。β、数据形状和计算顺序沿用源文件。
class DPO:
    def __init__(self, beta=0.1):
        # β 是标量，乘 reference 校正后的偏好 margin。
        self.beta = beta

    # token_logps 与 0/1 mask 同为 [B, T]，传入有限的 log-prob。
    def sequence_logps(self, token_logps, mask):
        # log π(y|x) = Σ_t m_t log π(y_t|x,y_<t)。逐项遮罩后沿 T 求和，[B,T] -> [B]。
        return (token_logps * mask).sum(dim=-1)

    # chosen 两份 [B, T_c]，rejected 两份 [B, T_r]。ref 由调用者冻结。
    def loss(self, chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps, chosen_mask, rejected_mask):
        # 当前策略 chosen 的 token log-prob [B,T_c] 沿有效 token 求和为 [B]。
        chosen_logps = self.sequence_logps(chosen_logps, chosen_mask)
        # 当前策略 rejected 的 token log-prob [B,T_r] 沿有效 token 求和为 [B]。
        rejected_logps = self.sequence_logps(rejected_logps, rejected_mask)
        # 固定 reference 的 chosen log-prob 用相同 chosen mask 求和，[B,T_c] -> [B]。
        ref_chosen_logps = self.sequence_logps(ref_chosen_logps, chosen_mask)
        # 固定 reference 的 rejected log-prob 用相同 rejected mask 求和，[B,T_r] -> [B]。
        ref_rejected_logps = self.sequence_logps(ref_rejected_logps, rejected_mask)

        # u = log π(y+|x) - log π(y-|x)，两份 [B] 相减，结果 [B]。
        policy_log_ratio = chosen_logps - rejected_logps
        # u_ref = log π_ref(y+|x) - log π_ref(y-|x)，结果 [B]。
        ref_log_ratio = ref_chosen_logps - ref_rejected_logps

        # z = β * (u - u_ref)，逐对计算，[B]。
        logits = self.beta * (policy_log_ratio - ref_log_ratio)

        # 逐对损失 ℓ = -log σ(z)，形状 [B]。
        loss = -F.logsigmoid(logits)

        # L_DPO = Σ_b ℓ_b / B，[B] -> 标量。
        return loss.mean()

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
    loss = DPO(beta=1.0).loss(chosen, rejected, ref_chosen, ref_rejected, chosen_mask, rejected_mask)
    # [1] 的偏好分数聚合成标量，预期为 -log σ(log 3) = -log 0.75。
    torch.testing.assert_close(loss, torch.tensor(-math.log(0.75)))
    # 梯度保持 [1,2]。选中回答的梯度为 -0.25，拒绝回答的有效位符号相反。
    loss.backward()
    torch.testing.assert_close(chosen.grad, torch.tensor([[-0.25, -0.25]]))
    torch.testing.assert_close(rejected.grad, torch.tensor([[0.25, 0.0]]))
    print("DPO loss:", loss.item())
