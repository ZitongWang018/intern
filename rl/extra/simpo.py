# 公式参考 llm-scratch-code 的 post_training/simpo.py。
import torch.nn.functional as F


def simpo_loss(chosen, rejected, chosen_mask, rejected_mask, beta, gamma):
    """chosen [B,T_c]，rejected [B,T_r]，mask 与各自 log-prob 同形。"""
    # sum(dim=-1) 去掉 token 轴，[B,T_c] -> [B]，两次 sum 分别给出 token log-prob 总和和有效长度。
    # clamp_min(1) 逐回答给长度设置下界，s_chosen=Σ(m*logp)/max(Σm,1)。
    chosen_score = (chosen * chosen_mask).sum(dim=-1) / chosen_mask.sum(dim=-1).clamp_min(1)
    # 同样沿末维归约，[B,T_r] -> [B] 的 rejected 平均 token log-prob。
    rejected_score = (rejected * rejected_mask).sum(dim=-1) / rejected_mask.sum(dim=-1).clamp_min(1)

    # 标量 β、γ 广播到 [B]。z=β*(s_chosen-s_rejected-γ)，logit 的实际 margin 是 βγ。
    logits = beta * (chosen_score - rejected_score - gamma)
    # F.logsigmoid 逐对计算 log σ(z)，mean() 对 B 对样本等权平均为标量。
    return -F.logsigmoid(logits).mean()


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
    loss = simpo_loss(chosen, rejected, chosen_mask, rejected_mask, beta=2.0, gamma=0.25)
    torch.testing.assert_close(loss, torch.tensor(math.log1p(math.exp(-0.5))))
    # 两份梯度同形 [1,2]，padding 位梯度为 0。
    loss.backward()
    assert chosen.grad[0, 0] < 0 < rejected.grad[0, 0]
    assert rejected.grad[0, 1] == 0
    print("SimPO loss:", loss.item())
