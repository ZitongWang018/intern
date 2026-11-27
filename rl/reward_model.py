import math

import torch
import torch.nn.functional as F


def reward_model_loss(chosen_scores, rejected_scores):
    """两份分数各为 [B]。每条回答由 reward model 输出一个标量。"""
    # Bradley–Terry 模型令 P(chosen ≻ rejected) = σ(r_chosen - r_rejected)。
    # loss = -mean(log σ(r_chosen - r_rejected))，[B] -> 标量。logsigmoid 避免先求概率再取 log。
    return -F.logsigmoid(chosen_scores - rejected_scores).mean()


if __name__ == "__main__":
    # [1] 的 chosen 分数，设为 log 3 使偏好概率容易手算。
    chosen = torch.tensor([math.log(3)], requires_grad=True)
    # [1] 的 rejected 分数，设为 0，因此分差是 log 3。
    rejected = torch.tensor([0.0], requires_grad=True)
    # 从样本级 [1] 的 log σ 聚合得到标量 loss。
    loss = reward_model_loss(chosen, rejected)
    # 两边分数都来自待训练的 reward model，因此都会产生 [1] 的梯度。
    loss.backward()
    # σ(log 3) = 3/(1 + 3) = 0.75，loss = -log 0.75。
    torch.testing.assert_close(loss, torch.tensor(-math.log(0.75)))
    # 对 chosen 的梯度为 σ(分差) - 1 = -0.25，梯度下降会提高该分数。
    torch.testing.assert_close(chosen.grad, torch.tensor([-0.25]))
    # 差值里 rejected 带负号，所以梯度是 +0.25。
    torch.testing.assert_close(rejected.grad, torch.tensor([0.25]))
    # 将零维 loss 张量转成 Python 标量输出。
    print("Reward model loss:", loss.item())
