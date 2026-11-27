import torch


def reinforce_loss(log_probs, returns, baseline=0.0):
    """log_probs、returns 同形，可为 [N] 或 [B, G]。baseline 可为标量或同形。"""
    # 标量 baseline 广播到输入形状。A_i = G_i - b_i，actor 更新时视为常量。
    advantages = (returns - baseline).detach()
    # 逐项相乘保留形状，再对所有 N 个元素平均。loss = -Σ_i(log π(a_i|s_i) * A_i) / N。
    return -(log_probs * advantages).mean()


if __name__ == "__main__":
    # N=2 个样本，各有两个离散动作。logits [2, 2]，初始动作概率为 1/2。
    logits = torch.zeros(2, 2, requires_grad=True)
    # 两条样本都选动作 0。索引形状 [2, 1] 对齐 gather 的动作轴。
    actions = torch.tensor([[0], [0]])
    # log_softmax 在动作轴做 log π = z - logsumexp(z)。
    # [2, 2] -> gather [2, 1] -> squeeze [2]，每条只保留所选动作。
    log_probs = logits.log_softmax(-1).gather(-1, actions).squeeze(-1)
    # [2] 的 baseline 故意启用梯度，用来检查 actor loss 的梯度边界。
    baseline = torch.tensor([1.0, 1.0], requires_grad=True)
    # returns [2] 减 baseline [2] 得到 A = [1, -1]，loss 为标量。
    loss = reinforce_loss(log_probs, torch.tensor([2.0, 0.0]), baseline)
    # 反传得到 logits.grad [2, 2]。
    loss.backward()
    # [:, 0] 抽出两个样本的动作 0 梯度，[2, 2] -> [2]。
    # ∂loss/∂z_i,a = -A_i * (1 - π(a_i|s_i)) / N。
    torch.testing.assert_close(logits.grad[:, 0], torch.tensor([-0.25, 0.25]))
    # baseline 通过 detach 固定，因此这里没有梯度。
    assert baseline.grad is None
    # 将 [2, 2] 的梯度取动作 0 列 [2] 后打印。
    print("Chosen-action gradients:", logits.grad[:, 0].tolist())
