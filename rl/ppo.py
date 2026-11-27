# 公式与默认参数参考 llm-scratch-code 的 post_training/ppo.py。
import torch


def compute_gae(rewards, values, done, gamma=0.95, lamda=0.9):
    """三份输入为 [B,T]，T 是时间轴，done 用数值 0/1，末尾 bootstrap 为 0。"""
    # 解包 shape 取批大小与步数。empty_like 分配同形同设备的 [B,T]，由倒序循环填满。
    batch_size, steps = rewards.shape
    advs = torch.empty_like(rewards)
    # new_zeros 延用 rewards 的 dtype 和 device。初始化尾部 A_T 与 V_next，均为 [B]。
    gae = next_value = rewards.new_zeros(batch_size)

    # 从 t=T-1 倒推到 0，因为 A_t 依赖 A_{t+1}。
    for t in reversed(range(steps)):
        # [:,t] 取所有轨迹的第 t 步，[B,T] -> [B]。m_t=1-done_t。
        not_done = 1.0 - done[:, t]
        # δ_t=r_t+γ*m_t*V_next-V_t，三项逐轨迹对应，输出 [B]。
        delta = rewards[:, t] + gamma * not_done * next_value - values[:, t]
        # A_t=δ_t+γλ*m_t*A_{t+1}，[B]。done=1 时切断后续优势。
        gae = delta + gamma * lamda * not_done * gae
        # 把 [B] 写入第 t 列，再把 V_t [B] 留给下一轮作为 V_next。
        advs[:, t] = gae
        next_value = values[:, t]

    # 价值目标 V_target=A+V_old，返回两份 [B,T]。
    return advs, advs + values


def ppo_loss(rewards, old_values, new_values, new_logps, old_logps, ref_logps,
             done, mask=None, clip=0.2, gamma=0.95, lamda=0.9,
             value_coef=0.5, kl_coef=0.01):
    """逐步输入均为 [B,T]，返回标量。old_logps、ref_logps 由调用方冻结。"""
    # 从旧 critic 的估值算两份 [B,T]。detach() 将优势和回归目标作为本次更新的常量。
    advs, targets = compute_gae(rewards, old_values, done, gamma, lamda)
    advs, targets = advs.detach(), targets.detach()

    # ρ=exp(log π_new-log π_old)，exp() 对 [B,T] 逐元素运算。
    ratio = (new_logps - old_logps).exp()
    # clamp 保持 [B,T]。先分别乘 A，再逐元素取两项的较小值。
    clipped_ratio = ratio.clamp(1 - clip, 1 + clip)
    # ℓ_pg=-min(ρA, clip(ρ)A)，输出 [B,T]。
    policy = -torch.minimum(ratio * advs, clipped_ratio * advs)
    # square() 逐元素平方。ℓ_V=0.5*(V_target-V_new)²，输出 [B,T]。
    value = 0.5 * (targets - new_values).square()

    # k3=[exp(d)-1-d]，其中 d=log π_ref-log π_new，两份中间量均为 [B,T]。
    d = ref_logps - new_logps
    kl = d.exp() - 1 - d
    # 逐 token 合并 ℓ_pg + c_V*ℓ_V + c_KL*k3，仍为 [B,T]。
    per_token = policy + value_coef * value + kl_coef * kl

    # mean() 跨所有位置求均值，[B,T] -> 标量。
    if mask is None:
        return per_token.mean()
    # 用 0/1 mask 只保留有效 token。L=Σ(m*loss)/max(Σm,1)。
    return (per_token * mask).sum() / mask.sum().clamp_min(1)


if __name__ == "__main__":
    import math

    # 采用源文件默认值，γ=0.95、λ=0.9、ε=0.2。
    # 以下逐步张量均为 [1,3]。前两步有效，最后一步为 padding。
    rewards = torch.tensor([[0.0, 1.0, 0.0]])
    old_values = torch.zeros_like(rewards)
    done = torch.tensor([[0.0, 1.0, 1.0]])
    mask = torch.tensor([[True, True, False]])
    # 从末尾倒推，A=[γλ*1,1,0]=[0.855,1,0]，旧 value 全零，所以目标相同。
    advantages, targets = compute_gae(rewards, old_values, done)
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
    loss = ppo_loss(rewards, old_values, new_values, new_logps, old_logps, old_logps, done, mask)
    torch.testing.assert_close(loss, torch.tensor(expected_total))
    # critic 的梯度形状 [1,3]，等于 0.5*(V-V_target)/2，padding 梯度为 0。
    loss.backward()
    torch.testing.assert_close(new_values.grad, torch.tensor([[-0.855 / 4, -1 / 4, 0.0]]))
    assert new_logps.grad[0, 2] == 0
    print("PPO total loss:", loss.item())
