# 公式参考 llm-scratch-code 的 post_training/reward_model_loss.py。
import torch.nn.functional as F


def reward_model_loss(chosen_rewards, rejected_rewards):
    """每个偏好对有两份标量分数，输入各为 [B]，输出为标量。"""
    # 两个 [B] 张量逐对相减，Δ=r_chosen-r_rejected。Bradley–Terry 偏好概率 P=σ(Δ)。
    logits = chosen_rewards - rejected_rewards
    # logsigmoid(Δ) 逐元素稳定算 log σ(Δ)。mean() 将 [B] -> 标量 L=-Σ log σ(Δ)/B。
    return -F.logsigmoid(logits).mean()


if __name__ == "__main__":
    import math

    import torch

    # 一对偏好样本。chosen 分数 log 3，rejected 分数 0，两份形状 [1]。
    chosen = torch.tensor([math.log(3)], requires_grad=True)
    rejected = torch.tensor([0.0], requires_grad=True)
    # σ(log 3) = 3/(1+3) = 0.75。loss [1] -> 标量 -log(0.75)。
    loss = reward_model_loss(chosen, rejected)
    torch.testing.assert_close(loss, torch.tensor(-math.log(0.75)))
    # 两边梯度形状 [1]，分别是 σ(Δ)-1 和 1-σ(Δ)。
    loss.backward()
    torch.testing.assert_close(chosen.grad, torch.tensor([-0.25]))
    torch.testing.assert_close(rejected.grad, torch.tensor([0.25]))
    print("Reward model loss:", loss.item())
