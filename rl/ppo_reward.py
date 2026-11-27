import torch


# 以下是 rollout 时用的固定奖励，构造过程不记录梯度。
@torch.no_grad()
def ppo_rewards(old_log_probs, ref_log_probs, scores, mask, beta=0.1):
    """log-probs 与 mask 为 [B, T]，回答级 scores 为 [B]，输出 [B, T]。"""
    # 生成 [T] 的 token 下标，和 mask 使用相同设备。
    positions = torch.arange(mask.size(-1), device=mask.device)
    # [T] 广播成 [B, T]，填掉无效位置再取最大下标。[B, T] -> [B, 1]。
    # last_b = max{t : M[b,t] = 1}，空回答用 -1。
    last = positions.masked_fill(~mask, -1).amax(-1, keepdim=True)
    # [T] 与 [B, 1] 广播比较得到 [B, T]。I_terminal[b,t] = 1[t = last_b]。
    terminal = positions == last
    # 逐 token 惩罚为 -β * (log π_old(a_t|s_t) - log π_ref(a_t|s_t))，形状 [B, T]。
    # 这个差值是 sampled KL 的 k1 项，padding 的惩罚置零。
    kl_penalty = -beta * (old_log_probs - ref_log_probs).masked_fill(~mask, 0)
    # scores [B] -> [B, 1] -> 广播到 [B, T]。
    # r[b,t] = KL_penalty[b,t] + I_terminal[b,t] * score_b。
    return kl_penalty + terminal * scores[:, None]


if __name__ == "__main__":
    # [2, 3] 的旧策略 log-prob，每个位置都设为 -1。
    old = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]])
    # [2, 3] 的参考策略 log-prob，每个位置都设为 -2。
    ref = torch.tensor([[-2.0, -2.0, -2.0], [-2.0, -2.0, -2.0]])
    # [2, 3]，第一条回答有两个有效 token，第二条为空。
    mask = torch.tensor([[True, True, False], [False, False, False]])
    # [2] 的回答级 reward 转为 [2, 3] 的 token rewards。
    rewards = ppo_rewards(old, ref, torch.tensor([2.0, 9.0]), mask)
    # 第一条每步惩罚 -0.1，第二个 token 另加 2。空回答保持全零。
    torch.testing.assert_close(rewards, torch.tensor([[-0.1, 1.9, 0.0], [0.0, 0.0, 0.0]]))
    # 将 [2, 3] 输出转成嵌套列表打印。
    print("Token rewards:", rewards.tolist())
