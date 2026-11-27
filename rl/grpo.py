# 上游源文件 https://github.com/lss-1138/llm-scratch-code/blob/main/post_training/grpo.py
# 上游 blob ae1f4aa0e7117612d907691c4b6a1fb3a394dacb。以下保留原始实现，补充中文注释和末尾自测。

import torch
import torch.nn as nn
import torch.nn.functional as F


# GRPO 以同一 prompt 的多条回答为一组。T 表示每条回答的 token 轴长度。
class GRPO:
    def __init__(self, clip=0.2, group_size=8, kl_coef=0.01, eps=1e-8):
        # ε_clip 是 ratio 裁剪的对称半径，区间 [1-ε_clip, 1+ε_clip]。
        self.clip = clip
        # G 是每组回答数，输入按同一 prompt 的 G 条回答连续排列。
        self.group_size = group_size
        # c_KL 是 reference KL 的标量系数。
        self.kl_coef = kl_coef
        # ε 是组内标准化分母的稳定项。
        self.eps = eps

    # N=B*G，B 个 prompt 各有 G 条回答，每条一个分数。
    def compute_group_advantages(self, rewards):
        # rewards: N = B * G
        # reshape 还原分组，[N] -> [B,G]。
        rewards = rewards.reshape(-1, self.group_size)
        # μ_b = Σ_g r[b,g]/G，沿 G 求均值并保留轴，[B,G] -> [B,1]。
        mean = rewards.mean(dim=-1, keepdim=True)
        # σ_b = sqrt(Σ_g (r[b,g]-μ_b)²/G)，总体标准差，[B,G] -> [B,1]。
        std = rewards.std(dim=-1, keepdim=True, unbiased=False)
        # 两份 [B,1] 广播至 [B,G]，A[b,g]=(r[b,g]-μ_b)/(σ_b+ε)。
        advs = (rewards - mean) / (std + self.eps)
        # 展平回 [N]，对齐后续每条回答的 token 维。
        return advs.view(-1) # N
    
    # loss 与 0/1 mask 同形，例如 [N,T]。传入有限的 loss。
    def mask_mean(self, loss, mask):
        # 省略 mask 时，所有位置都参与平均。
        if mask is None:
            # 按所有元素平均，[N,T] -> 标量。
            return loss.mean()
        # L = Σ(loss*m)/max(Σm,1)，[N,T] -> 标量。有效 token 等权。
        return (loss * mask).sum() / mask.sum().clamp_min(1)
    
    # advs [N]，new_logps、old_logps 和可选 mask 为 [N,T]。
    def policy_loss(self, advs, new_logps, old_logps, mask=None):
        # r_t = exp(log π_new - log π_old)，逐 token，形状 [N,T]。
        ratio = torch.exp(new_logps - old_logps)
        # 先为 token 新增长度为 1 的轴 [N] -> [N,1]，相乘时广播到 [N,T]。
        advs = advs.unsqueeze(-1) # N -> N,1
        # 逐 token loss ℓ = -min(r*A, clip(r,1-ε_clip,1+ε_clip)*A)。
        loss = -torch.min(
            # 未裁剪项 r*A；A 由 [N,1] 广播到 [N,T]。
            ratio * advs,
            # 裁剪项 clip(r)*A，形状同为 [N,T]。
            torch.clamp(ratio, 1-self.clip, 1+self.clip) * advs
        )
        # 跨所有有效 token 平均，[N,T] -> 标量。
        return self.mask_mean(loss, mask)
    
    # 两份 log-prob 都为逐 token [N,T]。
    def k1_loss(self, new_logps, ref_logps, mask=None):
        # 单样本估计 k1 = log π_new - log π_ref，形状 [N,T]。
        kl_penalty = new_logps - ref_logps
        # 掩码聚合，[N,T] -> 标量。
        return self.mask_mean(kl_penalty, mask)
    
    # 两份 log-prob 都为逐 token [N,T]。
    def k3_loss(self, new_logps, ref_logps, mask=None):
        # d = log π_ref - log π_new，形状 [N,T]。
        logr = ref_logps - new_logps
        # k3 = exp(d)-1-d，逐 token 得到 [N,T]。
        kl_penalty = torch.exp(logr) - 1 - logr
        # 掩码聚合，[N,T] -> 标量。
        return self.mask_mean(kl_penalty, mask)

    # rewards [N]，log-prob 和 mask [N,T]。old/ref 由调用者冻结。
    def total_loss(self, rewards, new_logps, old_logps, ref_logps, mask=None):
        # 每条回答的 reward [N] 转为逐回答的 A [N]。
        advs = self.compute_group_advantages(rewards)
        # 固定 advantage，detach 后仍为 [N]。
        advs = advs.detach()

        # 按有效 token 求 clipped policy loss，输出标量。
        pg_loss = self.policy_loss(advs, new_logps, old_logps, mask)
        # 按有效 token 求 k3 KL，输出标量。
        kl_loss = self.k3_loss(new_logps, ref_logps, mask)

        # L_total = L_pg + c_KL*L_KL，合并两个标量。
        total_loss = pg_loss + self.kl_coef * kl_loss

        # 返回标量的 GRPO 更新目标。
        return total_loss

if __name__ == "__main__":
    # 一组两条回答，G=2，N=2。r=[0,1] 的 μ=σ=0.5，A=[-1,1]。
    grpo = GRPO(group_size=2)
    rewards = torch.tensor([0.0, 1.0])
    torch.testing.assert_close(grpo.compute_group_advantages(rewards), torch.tensor([-1.0, 1.0]))
    # new、old、ref 均为 [N,T]=[2,2]。相同 log-prob 让 ratio=1，k3=0。
    new = torch.full((2, 2), -1.0, requires_grad=True)
    old = new.detach().clone()
    ref = old.clone()
    # 第一条占 2 个有效 token，第二条 1 个。mask 形状 [2,2]。
    mask = torch.tensor([[True, True], [True, False]])
    # 逐 token loss 为 [1,1,-1]，按源码做 token 等权均值 (1+1-1)/3。
    loss = grpo.total_loss(rewards, new, old, ref, mask)
    torch.testing.assert_close(loss, torch.tensor(1 / 3))
    # ratio=1 且未裁剪，token 梯度为 -A/3，k3 在此处的梯度为零。
    loss.backward()
    torch.testing.assert_close(new.grad, torch.tensor([[1 / 3, 1 / 3], [-1 / 3, 0.0]]))
    print("GRPO total loss:", loss.item())
