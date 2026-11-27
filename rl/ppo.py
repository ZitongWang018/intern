# 上游源文件 https://github.com/lss-1138/llm-scratch-code/blob/main/post_training/ppo.py
# 上游 blob 3eef9cf606d221d2e0c2ab28dc8dc55065573817。以下保留原始实现，补充中文注释和末尾自测。

import torch
import torch.nn as nn
import torch.nn.functional as F


# PPO clipped policy、value 回归、k3 正则和 GAE 的简洁实现。
class PPO:
    def __init__(self, clip=0.2, gamma=0.95, lamda=0.9, value_coef=0.5, kl_coef=0.01):
        # ε 是标量，ratio 的裁剪区间为 [1-ε, 1+ε]。
        self.clip = clip
        # γ 是标量，折扣后续状态价值和优势。
        self.gamma = gamma
        # λ 是标量，与 γ 共同控制 GAE 的递推权重。
        self.lamda = lamda
        # c_V 是标量，用来加权 critic loss。
        self.value_coef = value_coef
        # c_KL 是标量，用来加权 reference KL。
        self.kl_coef = kl_coef


    # 输入 rewards、values、done 都是 [B, T]，done 用数值 0/1。
    def compute_gae(self, rewards, values, done):
        # 读取批大小 B 和时间长度 T。时间轴在末尾。
        B, T = rewards.shape
        # 分配 [B,T] 用于保存各步优势。
        advs = torch.empty_like(rewards)
        # 初始化 A_T=0，递推变量形状 [B]。
        gae = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)

        # 从 t=T-1 倒序计算到 t=0，因为 A_t 依赖 A_{t+1}。
        for t in reversed(range(T)):
            # 最后一步的 next value 在这份实现中约定为 0。
            if t == T-1:
                # 为 B 条轨迹构造 V_next=[0,...,0]，形状 [B]。
                next_value = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
            # 其余位置从现有 value 张量读取下一步估值。
            else:
                # values[:, t+1] 将 [B,T] -> [B]，对应 V(s_{t+1})。
                next_value = values[:, t+1]
            # done[:,t] 将 [B,T] -> [B]。m_t=1-done_t，决定是否继续 bootstrap。
            not_done = 1.0 - done[:, t]

            # δ_t = r_t + γ*m_t*V(s_{t+1}) - V(s_t)。两个 [:,t] 都把 [B,T] -> [B]。
            delta = rewards[:, t] + self.gamma * not_done * next_value - values[:, t]
            # A_t = δ_t + γ*λ*m_t*A_{t+1}。逐轨迹递推，形状 [B]。
            gae = delta + self.lamda * self.gamma * not_done * gae
            # 把 [B] 的 A_t 写入 [B,T] 的第 t 列。
            advs[:, t] = gae

        # V_target = A + V_old，两个 [B,T] 逐项相加。
        returns = advs + values
        # 返回优势和 critic 目标，都是 [B,T]。
        return advs, returns 
    
    # loss 与 0/1 mask 同形，通常为 [B,T]。传入数值有限的 loss。
    def mask_mean(self, loss, mask):
        # 省略 mask 时，所有位置都参与平均。
        if mask is None:
            # 按所有元素取平均，[B,T] -> 标量。
            return loss.mean()
        # L = Σ(loss*m) / max(Σm,1)。分子分母分别把 [B,T] -> 标量。
        return (loss * mask).sum() / mask.sum().clamp_min(1)
    
    # advs、new_logps、old_logps 通常都为 [B,T]。采样 old_logps 由调用者固定。
    def policy_loss(self, advs, new_logps, old_logps, mask=None):
        # r_t = exp(log π_new(a_t|s_t) - log π_old(a_t|s_t))，结果 [B,T]。
        ratio = torch.exp(new_logps - old_logps)

        # 逐位置计算 ℓ_t = -min(r_t*A_t, clip(r_t,1-ε,1+ε)*A_t)。
        loss = -torch.min(
            # 未裁剪的乘积 r_t*A_t，[B,T]。
            ratio * advs,
            # 裁剪后再乘 A_t，两项分别同为 [B,T]。
            torch.clamp(ratio, 1-self.clip, 1+self.clip) * advs
        )
        # 将逐 token loss [B,T] 按有效位置聚合为标量。
        return self.mask_mean(loss, mask)
    
    # returns 与 values 同形，通常 [B,T]，分别表示回归目标和当前估值。
    def value_loss(self, returns, values, mask=None):
        # 逐位置误差 ℓ_V = 0.5*(V_target - V_new)²，形状不变。
        loss = 0.5 * (returns - values) ** 2
        # 有 mask 时只平均有效位置，输出标量。
        return self.mask_mean(loss, mask)
    
    # 两份逐 token log-prob 同形，例如 [B,T]。单样本 k1 估计。
    def k1_loss(self, new_logps, ref_logps, mask=None):
        # k1 = log π_new - log π_ref，形状保持 [B,T]。
        kl_penalty = new_logps - ref_logps
        # 跨有效 token 平均，[B,T] -> 标量。
        return self.mask_mean(kl_penalty, mask)
    
    # 两份逐 token log-prob 同形，例如 [B,T]。单样本 k3 估计。
    def k3_loss(self, new_logps, ref_logps, mask=None):
        # d = log π_ref - log π_new，形状 [B,T]。
        logr = ref_logps - new_logps
        # k3 = exp(d)-1-d，逐 token 算出 [B,T]。
        kl_penalty = torch.exp(logr) - 1 - logr
        # 跨有效 token 平均，[B,T] -> 标量。
        return self.mask_mean(kl_penalty, mask)

    # 所有逐步张量都为 [B,T]。调用者固定 old/ref log-prob；done 为数值 0/1。
    def total_loss(self, rewards, old_values, new_values, new_logps, old_logps, ref_logps, done, mask=None):
        # 从 rollout rewards、旧估值和终止标记得到两个 [B,T] 张量。
        advs, returns = self.compute_gae(rewards, old_values, done)
        # 固定 actor 更新时的 A_t，detach 不改变 [B,T]。
        advs = advs.detach()
        # 固定 critic 回归目标，detach 不改变 [B,T]。
        returns = returns.detach()

        # 算 PPO clipped surrogate，[B,T] -> 标量 L_pg。
        pg_loss = self.policy_loss(advs, new_logps, old_logps, mask)
        # 算 critic 回归误差，[B,T] -> 标量 L_V。
        value_loss = self.value_loss(returns, new_values, mask)
        # 算 k3 reference 正则，[B,T] -> 标量 L_KL。
        kl_loss = self.k3_loss(new_logps, ref_logps, mask)

        # L_total = L_pg + c_V*L_V + c_KL*L_KL。三个标量相加。
        total_loss = pg_loss + self.value_coef * value_loss + self.kl_coef * kl_loss

        # 返回一次 PPO 更新的标量目标。
        return total_loss

if __name__ == "__main__":
    import math

    # 采用源文件默认值，γ=0.95、λ=0.9、ε=0.2。
    ppo = PPO()
    # 以下逐步张量均为 [1,3]。前两步有效，最后一步为 padding。
    rewards = torch.tensor([[0.0, 1.0, 0.0]])
    old_values = torch.zeros_like(rewards)
    done = torch.tensor([[0.0, 1.0, 1.0]])
    mask = torch.tensor([[True, True, False]])
    # 从末尾倒推，A=[γλ*1,1,0]=[0.855,1,0]，旧 value 全零，所以目标相同。
    advantages, targets = ppo.compute_gae(rewards, old_values, done)
    torch.testing.assert_close(advantages, torch.tensor([[0.855, 1.0, 0.0]]))
    torch.testing.assert_close(targets, advantages)
    # ratio=[1.5,0.5,1]，ref 与冻结的 old 相同。所有 log-prob 都是 [1,3]。
    old_logps = torch.full_like(rewards, math.log(0.5))
    new_logps = torch.tensor([[0.75, 0.25, 0.5]]).log().requires_grad_()
    new_values = torch.zeros_like(rewards, requires_grad=True)
    # 有效位置的 clipped loss 为 -(1.2*0.855+0.5*1)/2，另加 value loss 与 k3。
    expected_pg = -(1.2 * 0.855 + 0.5) / 2
    expected_value = (0.855**2 + 1) / 4
    # k3 = q/p - 1 - log(q/p)。ref/new 在两个有效位置分别是 2/3 和 2。
    expected_kl = sum(r - 1 - math.log(r) for r in (2 / 3, 2)) / 2
    expected_total = expected_pg + 0.5 * expected_value + 0.01 * expected_kl
    # 用整条 PPO 路径验证总标量损失。
    loss = ppo.total_loss(rewards, old_values, new_values, new_logps, old_logps, old_logps, done, mask)
    torch.testing.assert_close(loss, torch.tensor(expected_total))
    # critic 的梯度形状 [1,3]，等于 0.5*(V-V_target)/2，padding 梯度为 0。
    loss.backward()
    torch.testing.assert_close(new_values.grad, torch.tensor([[-0.855 / 4, -1 / 4, 0.0]]))
    assert new_logps.grad[0, 2] == 0
    print("PPO total loss:", loss.item())
