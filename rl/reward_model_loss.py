# 上游源文件 https://github.com/lss-1138/llm-scratch-code/blob/main/post_training/reward_model_loss.py
# 上游 blob 709ddb56b00a63c4d2699c2696ce310d18ac538c。以下保留原始实现，补充中文注释和末尾自测。

import torch.nn.functional as F

# Bradley–Terry 偏好损失。两份输入都是 [B]，B 是偏好对数。
class RewardModelLoss:
    def loss(self, chosen_rewards, rejected_rewards):
        # 逐对求分差 Δ = r_chosen - r_rejected，[B] -> [B]。
        logits = chosen_rewards - rejected_rewards
        # p(chosen ≻ rejected) = σ(Δ)，逐对负对数似然为 -log σ(Δ)，形状 [B]。
        loss = -F.logsigmoid(logits)
        # L = -Σ_b log σ(Δ_b) / B，[B] -> 标量。
        return loss.mean()

if __name__ == "__main__":
    import math

    import torch

    # 一对偏好样本。chosen 分数 log 3，rejected 分数 0，两份形状 [1]。
    chosen = torch.tensor([math.log(3)], requires_grad=True)
    rejected = torch.tensor([0.0], requires_grad=True)
    # σ(log 3) = 3/(1+3) = 0.75。loss [1] -> 标量 -log(0.75)。
    loss = RewardModelLoss().loss(chosen, rejected)
    torch.testing.assert_close(loss, torch.tensor(-math.log(0.75)))
    # 两边梯度形状 [1]，分别是 σ(Δ)-1 和 1-σ(Δ)。
    loss.backward()
    torch.testing.assert_close(chosen.grad, torch.tensor([-0.25]))
    torch.testing.assert_close(rejected.grad, torch.tensor([0.25]))
    print("Reward model loss:", loss.item())
