# Adapted from the DPO authors' trainers.py (Apache-2.0).
# https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py
# Changes: standard DPO only, frozen reference, mean reduction, executable example.
# License: licenses/dpo-APACHE-2.0.txt
import math

import torch
import torch.nn.functional as F

from log_probs import sequence_log_probs


def dpo_loss(policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps, beta=0.1):
    """四份 log-prob 均为序列级 [B]，每个位置对应一对偏好样本。"""
    # 当前策略的 log-odds，u = log π(y+|x) - log π(y-|x)，形状 [B]。
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    # 固定 reference 的 log-odds，u_ref = log π_ref(y+|x) - log π_ref(y-|x)，形状 [B]。
    ref_logratios = reference_chosen_logps - reference_rejected_logps
    # 偏好 margin Δ = u - u_ref，输出 [B]。detach 阻断 reference 路径的梯度。
    logits = pi_logratios - ref_logratios.detach()
    # L_DPO = -mean(log σ(β * Δ))。logsigmoid 逐对计算 [B]，再取均值为标量。
    return -F.logsigmoid(beta * logits).mean()


if __name__ == "__main__":
    # [2, 2] 的两条序列共享 prompt token 0，第一条 chosen，第二条 rejected。
    ids = torch.tensor([[0, 1], [0, 0]])
    # next-token shift 后每条只剩一个 target，[2, 1] 的 completion mask 全 True。
    mask = torch.ones(2, 1, dtype=torch.bool)
    # policy logits [2, 2, 2] = [序列数, 序列长度, 词表大小]。
    # 位置 0 的 log 权重是 log([1, 3])，所以 chosen/rejected 概率为 3/4 和 1/4。
    logits = torch.tensor([[[1.0, 3.0], [1.0, 1.0]]] * 2).log().requires_grad_()
    # 同形 [2, 2, 2] 的 reference logits 全零，每个动作概率都是 1/2。
    ref_logits = torch.zeros_like(logits, requires_grad=True)
    # 先对每条序列求和得到 [2]，再 split 成两个 [1] 分别对应 chosen 和 rejected。
    chosen, rejected = sequence_log_probs(logits, ids, mask).split(1)
    # reference 路径做相同聚合，[2, 2, 2] -> [2] -> 两个 [1]。
    ref_chosen, ref_rejected = sequence_log_probs(ref_logits, ids, mask).split(1)
    # u = log(0.75/0.25) = log 3，u_ref = 0，β=1。因此预期 loss = -log 0.75。
    loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=1.0)
    # 对标量 loss 反传，policy logits.grad 为 [2, 2, 2]。
    loss.backward()
    # 验证数值和手推一致。
    torch.testing.assert_close(loss, torch.tensor(-math.log(0.75)))
    # 三个下标选出两个标量。梯度下降提高 chosen token logit，降低 rejected token logit。
    assert logits.grad[0, 0, 1] < 0 < logits.grad[1, 0, 0]
    # reference 虽然开启了梯度，DPO loss 内将其固定，因此 grad 仍为 None。
    assert ref_logits.grad is None
    # 打印标量 loss。
    print("DPO loss:", loss.item())
