# 上游源文件 https://github.com/lss-1138/llm-scratch-code/blob/main/post_training/simpo.py
# 上游 blob 6c337b18e7a4110e1e14d960c94e3e8839c24536。以下保留原始实现，补充中文注释和末尾自测。

import torch.nn.functional as F

# SimPO 用回答的平均 token log-prob 构造偏好 margin。
class SimPO:
    def __init__(self, beta, gamma):
        # β 是标量，缩放整个偏好 margin。
        self.beta = beta
        # γ 是平均 log-prob 单位的 margin，logit 中实际减去 βγ。
        self.gamma = gamma

    # token_logps 与 0/1 mask 同形 [B,T]，传入有限的 log-prob。
    def sequence_avg_logps(self, token_logps, mask):
        # 逐回答求 Σ_t m_t*logp_t，[B,T] -> [B]。
        token_sum = (token_logps * mask).sum(dim=-1)
        # length = max(Σ_t m_t,1)，[B,T] -> [B]。
        length = mask.sum(dim=-1).clamp(1)
        # s = token_sum/length，保留 [B]。
        return token_sum / length
    
    # chosen 两份输入为 [B,T_c]，rejected 两份为 [B,T_r]。
    def loss(self, chosen_logps, rejected_logps, chosen_mask, rejected_mask):
        # chosen 的平均 token log-prob，[B,T_c] -> [B]。
        chosen_score = self.sequence_avg_logps(chosen_logps, chosen_mask)
        # rejected 的平均 token log-prob，[B,T_r] -> [B]。
        rejected_score = self.sequence_avg_logps(rejected_logps, rejected_mask)

        # z = β * (s_chosen - s_rejected - γ)，形状 [B]。
        logits = self.beta * (chosen_score - rejected_score - self.gamma)
        # 逐对负对数似然 ℓ = -log σ(z)，形状 [B]。
        loss = -F.logsigmoid(logits)
        # L_SimPO = Σ_b ℓ_b/B，[B] -> 标量。
        return loss.mean()

if __name__ == "__main__":
    import math

    import torch

    # chosen 长度 2，平均 log-prob -1。rejected 长度 1，平均 -1.5。
    chosen = torch.tensor([[-1.0, -1.0]], requires_grad=True)
    rejected = torch.tensor([[-1.5, -99.0]], requires_grad=True)
    # 两份 log-prob 和对应 mask 都为 [1,2]，-99 是有限的 padding 值。
    chosen_mask = torch.tensor([[True, True]])
    rejected_mask = torch.tensor([[True, False]])
    # 源码 z = 2*(-1 - (-1.5) - 0.25)=0.5，loss = log(1+exp(-0.5))。
    loss = SimPO(beta=2.0, gamma=0.25).loss(chosen, rejected, chosen_mask, rejected_mask)
    torch.testing.assert_close(loss, torch.tensor(math.log1p(math.exp(-0.5))))
    # 两份梯度同形 [1,2]，padding 位梯度为 0。
    loss.backward()
    assert chosen.grad[0, 0] < 0 < rejected.grad[0, 0]
    assert rejected.grad[0, 1] == 0
    print("SimPO loss:", loss.item())
