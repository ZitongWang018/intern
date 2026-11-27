# 公式与默认参数参考 llm-scratch-code 的 post_training/grpo.py。
import torch


def grpo_loss(rewards, new, old, ref, mask=None, group_size=8,
              clip=0.2, beta=0.01, eps=1e-8):
    """rewards [N]，new/old/ref/可选 mask [N,T]，N=B*G。同组回答须连续排列。"""
    # reshape(-1, G) 由元素个数推断 B，将逐回答分数 [N] 恢复为 [B,G]。
    groups = rewards.reshape(-1, group_size)
    # dim=-1 只沿回答轴 G 聚合。keepdim=True 保留长度 1 的轴，便于和 [B,G] 广播。
    mean = groups.mean(dim=-1, keepdim=True)  # [B,G] -> [B,1]，μ = sum(R) / G
    # unbiased=False 以 G 为分母求总体方差，组里只有 1 条回答时 std=0。
    std = groups.std(dim=-1, keepdim=True, unbiased=False)  # [B,G] -> [B,1]
    # A = (R-μ)/(σ+ε)。先广播到 [B,G]，再合并 B、G 并加 token 轴，得到 [N,1]。
    # detach() 保留数值和形状，对本次策略更新固定 advantage。
    adv = ((groups - mean) / (std + eps)).reshape(-1, 1).detach()

    # 对同一个采样 token，ρ=π_new/π_old=exp(log π_new-log π_old)，逐元素得到 [N,T]。
    # 调用方应冻结采样策略 old 和参考策略 ref。
    ratio = (new - old).exp()
    # clamp(min, max) 将每个 ratio 限在 [1-c,1+c]，形状仍为 [N,T]。
    clipped_ratio = ratio.clamp(1 - clip, 1 + clip)
    # 两个乘积都把 [N,1] 的 A 广播到 token 轴。minimum 对两个 [N,T] 逐元素取较小值。
    # 最大化 surrogate 等价于最小化 ℓ_pg = -min(ρA, clip(ρ)A)。
    policy = -torch.minimum(ratio * adv, clipped_ratio * adv)

    # d=log π_ref-log π_new。k3=exp(d)-1-d，都是逐 token 的 [N,T]。
    d = ref - new
    kl = d.exp() - 1 - d
    # 标量 β 广播到 [N,T]，逐 token 目标为 ℓ_pg + β*k3。
    per_token = policy + beta * kl

    # mean() 不指定 dim 时聚合所有轴，[N,T] -> 标量。
    if mask is None:
        return per_token.mean()
    # 0/1 mask 清除无效位，sum() 聚合两轴。clamp_min(1) 让空 mask 的分母为 1。
    # 有效 token 等权，L = Σ(m*loss) / max(Σm, 1)。
    return (per_token * mask).sum() / mask.sum().clamp_min(1)


if __name__ == "__main__":
    # 一组两条回答，G=2，N=2。r=[0,1] 的 μ=σ=0.5，A=[-1,1]。
    rewards = torch.tensor([0.0, 1.0])
    # new、old、ref 均为 [N,T]=[2,2]。相同 log-prob 让 ratio=1，k3=0。
    new = torch.full((2, 2), -1.0, requires_grad=True)
    old = new.detach().clone()
    ref = old.clone()
    # 第一条占 2 个有效 token，第二条 1 个。mask 形状 [2,2]。
    mask = torch.tensor([[True, True], [True, False]])
    # 逐 token loss 为 [1,1,-1]，按源码做 token 等权均值 (1+1-1)/3。
    loss = grpo_loss(rewards, new, old, ref, mask, group_size=2)
    torch.testing.assert_close(loss, torch.tensor(1 / 3))
    # ratio=1 且未裁剪，token 梯度为 -A/3，k3 在此处的梯度为零。
    loss.backward()
    torch.testing.assert_close(new.grad, torch.tensor([[1 / 3, 1 / 3], [-1 / 3, 0.0]]))
    print("GRPO total loss:", loss.item())
