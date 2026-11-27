import torch


def completion_mask(attention_mask, is_completion):
    """两个输入都是布尔 [B, L]。如果采样了 EOS，就将它标为 completion。"""
    # 丢掉位置 0，[B, L] -> [B, L-1]，对齐 next-token targets。
    # M[b,t] = attention[b,t+1] ∧ is_completion[b,t+1]。
    return attention_mask[:, 1:] & is_completion[:, 1:]


def masked_mean(values, mask, dim=None):
    """values 和 mask 同形。sum(dim) 去掉 dim 轴，sum(None) 返回标量。"""
    # masked_fill 保留形状，将无效值清零再加总，得到 Σ_{i∈valid} x_i。
    total = values.masked_fill(~mask, 0).sum(dim=dim)
    # 分母聚合维度与 total 相同。均值 = Σ_{i∈valid} x_i / max(Σ_i M_i, 1)。
    return total / mask.sum(dim=dim).clamp_min(1)


def response_mean(values, mask):
    """末轴为 token 轴。典型输入是 [B, T] 或 [B, G, T]。"""
    # 每条回答沿 token 轴平均，[B, T] -> [B] 或 [B, G, T] -> [B, G]。
    per_response = masked_mean(values, mask, dim=-1)
    # any(-1) 得到同形的非空回答标记，再对有效回答等权平均为标量。
    return masked_mean(per_response, mask.any(dim=-1))


if __name__ == "__main__":
    # [2, 5] 的有效位置。第一条左 padding，第二条右 padding。
    attention = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    # [2, 5] 的回答位置，分别含 2 和 1 个 completion token。
    response = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 1, 0, 0]], dtype=torch.bool)
    # shift 后是 [2, 4]，和下一行的待聚合数值对齐。
    mask = completion_mask(attention, response)
    # [2, 4] 的玩具数据。填 99 是为了让漏 mask 的错误容易暴露。
    values = torch.tensor([[99.0, 99.0, 1.0, 3.0], [99.0, 8.0, 99.0, 99.0]])
    # token 等权，标量 (1 + 3 + 8) / 3 = 4。
    torch.testing.assert_close(masked_mean(values, mask), torch.tensor(4.0))
    # 回答等权，[2, 4] -> [2] -> 标量 ((1 + 3) / 2 + 8) / 2 = 5。
    torch.testing.assert_close(response_mean(values, mask), torch.tensor(5.0))
    # 形状相同的全空 mask。所有回答都无有效 token，约定均值为 0。
    torch.testing.assert_close(response_mean(values, torch.zeros_like(mask)), torch.tensor(0.0))
    # 打印刚通过断言的两个标量。
    print("Token mean and response mean:", 4.0, 5.0)
