import torch

from completion_mask import response_mean
from entropy_kl import sampled_k3
from grpo_advantage import group_advantages
from importance_sampling import importance_ratio
from ppo import clipped_policy_terms


def grpo_loss(new, old, ref, rewards, mask, clip=0.2, beta=0.04):
    """log-probs 和 mask 为 [B, G, T]，rewards 为 [B, G]，输出为标量。

    B 是 prompt 数，G 是每组回答数，T 是回答 token 数的上限。
    """
    # new 是待更新策略的 log-prob。无效 token 先清零，形状保持 [B, G, T]。
    new = new.masked_fill(~mask, 0)
    # old 是产生 rollout 的策略。无效位置同样清零，以便两份 log-prob 相减。
    old = old.masked_fill(~mask, 0)
    # ref 是固定的参考策略，不接收梯度。mask 后形状保持 [B, G, T]。
    ref = ref.detach().masked_fill(~mask, 0)
    # A[b,g] = (r[b,g] - μ_b) / (σ_b + ε)。[B, G] -> [B, G, 1]，供 token 轴广播。
    advantages = group_advantages(rewards).unsqueeze(-1)
    # r[b,g,t] = exp(log π_new - log π_old)，[B, G, T]，old 在 helper 内固定。
    ratio = importance_ratio(new, old)
    # A 沿 T 广播得到 [B, G, T]。逐 token loss = -min(r*A, clip(r, 1-ε, 1+ε)*A)。
    policy_terms = clipped_policy_terms(ratio, advantages, clip, clip)
    # ℓ = log π_ref - log π_new。k3 = exp(ℓ) - 1 - ℓ，形状同为 [B, G, T]。
    # L = mean_{有效回答}(Σ_{有效 token}(policy_loss + β*k3) / token数)。
    # 先沿 T 聚合为 [B, G]，再跨有效回答平均得到标量。
    return response_mean(policy_terms + beta * sampled_k3(new, ref), mask)


if __name__ == "__main__":
    # 一组两条回答，每条最多两个 token。new [1, 2, 2] 开启梯度。
    new = torch.full((1, 2, 2), -1.0, requires_grad=True)
    # [1, 2, 2] 的 old 取相同数值，得到全 1 的 ratio，故意开启梯度用于自测。
    old = new.detach().clone().requires_grad_()
    # [1, 2, 2] 的 ref 也取相同数值，因此 k3 和 k3 的一阶导数都是 0。
    ref = old.detach().clone().requires_grad_()
    # [1, 2] 的奖励，组内 advantage 约为 [-1, 1]。
    rewards = torch.tensor([[0.0, 1.0]])
    # [1, 2, 2] 的 mask。第一条回答两步，第二条一步。
    mask = torch.tensor([[[True, True], [True, False]]])
    # 两个回答先各自做 token 平均 [1, 2]，再做等权均值得到标量。
    loss = grpo_loss(new, old, ref, rewards, mask)
    # 反传得到 new.grad [1, 2, 2]。
    loss.backward()
    # 两条回答各自 loss 约为 +1 和 -1，平均为 0。
    torch.testing.assert_close(loss, torch.tensor(0.0))
    # 未裁剪处梯度为 -A / (回答数 * 本回答 token 数)，padding 梯度为 0。
    torch.testing.assert_close(new.grad, torch.tensor([[[0.25, 0.25], [-0.5, 0.0]]]))
    # old 和 ref 都不接收 policy 梯度。
    assert old.grad is None and ref.grad is None
    # 打印 [1, 2, 2] 的逐 token 梯度。
    print("GRPO token gradients:", new.grad.tolist())
