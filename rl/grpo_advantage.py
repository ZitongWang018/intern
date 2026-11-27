import torch


# reward 和由它算出的 advantage 在 policy 更新中视为常量。
@torch.no_grad()
def group_advantages(rewards, eps=1e-6):
    """rewards 和输出都是 [B, G]。B 是 prompt 数，G 是每组回答数。"""
    # 组均值 μ_b = Σ_g r[b,g] / G。[B, G] -> [B, 1]，广播相减后回到 [B, G]。
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    # 总体标准差 σ_b = sqrt(Σ_g (r[b,g] - μ_b)² / G)。[B, G] -> [B, 1]。
    # 用总体标准差，G=1 时 σ_b=0。
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    # [B, 1] 广播到 [B, G]。A[b,g] = (r[b,g] - μ_b) / (σ_b + ε)。
    # 全组奖励相同则分子全零，ε 让结果为 0。
    return centered / (std + eps)


if __name__ == "__main__":
    # [3, 2] 的回答分数，三组依次为有对有错、全对、全错。
    rewards = torch.tensor([[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    # 标准化后仍为 [3, 2]。
    advantages = group_advantages(rewards)
    # 第一组 μ=σ=0.5，A 约为 [-1, 1]。后两组 A 都为 0。
    torch.testing.assert_close(advantages, torch.tensor([[-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]))
    # 单回答 [1, 1] 的组内中心化分子为 0，输出同形且数值为 0。
    torch.testing.assert_close(group_advantages(torch.tensor([[1.0]])), torch.zeros(1, 1))
    # 将 [3, 2] 的结果转为嵌套列表打印。
    print("Group advantages:", advantages.tolist())
