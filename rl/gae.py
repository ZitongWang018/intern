import torch


# 优势和价值目标来自采样数据，整个计算不进入反向传播。
@torch.no_grad()
def gae(rewards, values, next_values, terminated, truncated, gamma=0.99, lam=0.95):
    """输入与两个输出均为 [T, B]，T 是步数，B 是并行轨迹数。

    截断时 next_values[t] 用 reset 之前的最后状态估值。
    """
    # 为各步优势分配 [T, B] 缓冲区，和 values 同设备同数据类型。
    advantages = torch.zeros_like(values)
    # values[0] 去掉时间轴 [T, B] -> [B]，令 A_T = 0。
    carry = torch.zeros_like(values[0])
    # A_t 依赖 A_{t+1}，从最后一步向前递推。
    for t in reversed(range(len(rewards))):
        # [T, B] -> [B]。真正终止时令下一个状态的价值为 0。
        # bootstrap_t = (1 - terminated_t) * V(s_{t+1})。
        bootstrap = next_values[t].masked_fill(terminated[t], 0)
        # 三项均为 [B]。TD 残差 δ_t = r_t + γ * bootstrap_t - V(s_t)。
        delta = rewards[t] + gamma * bootstrap - values[t]
        # 取第 t 步的两个标记 [T, B] -> [B]，任一发生都切断递推。
        boundary = terminated[t] | truncated[t]
        # [B]。A_t = δ_t + γλ * (1 - boundary_t) * A_{t+1}。
        carry = delta + gamma * lam * carry.masked_fill(boundary, 0)
        # 将 [B] 写回 [T, B] 的第 t 行。
        advantages[t] = carry
    # A 与价值回归目标均为 [T, B]。V_target,t = A_t + V(s_t)。
    return advantages, advantages + values


if __name__ == "__main__":
    # 一条三步序列，以下五个输入都为 [3, 1]。
    rewards = torch.tensor([[1.0], [2.0], [10.0]])
    # 各步采样时的状态估值 V(s_t)。
    values = torch.tensor([[0.5], [1.0], [2.0]])
    # 中间一步截断后仍用 4.0 bootstrap，最后一步的 99.0 会被清零。
    next_values = torch.tensor([[1.0], [4.0], [99.0]])
    # 最后一步真正终止。
    terminated = torch.tensor([[False], [False], [True]])
    # 第二步截断，第三步属于新轨迹。
    truncated = torch.tensor([[False], [True], [False]])
    # γ = 0.5、λ = 1，得到两份 [3, 1] 的输出。
    advantages, targets = gae(rewards, values, next_values, terminated, truncated, 0.5, 1.0)
    # [:, 0] 将 [3, 1] -> [3]。δ = [1, 3, 8]，A = [1 + 0.5*3, 3, 8]。
    torch.testing.assert_close(advantages[:, 0], torch.tensor([2.5, 3.0, 8.0]))
    # [:, 0] 将 [3, 1] -> [3]。逐项算 A + V = [3, 4, 10]。
    torch.testing.assert_close(targets[:, 0], torch.tensor([3.0, 4.0, 10.0]))
    # 两次 flatten 都将 [3, 1] -> [3]，再转成列表展示。
    print("GAE and value targets:", advantages.flatten().tolist(), targets.flatten().tolist())
