import math

import torch

from completion_mask import completion_mask


def token_log_probs(logits, input_ids):
    """logits [B, L, V]，input_ids [B, L]，输出 [B, L-1]。V 是词表大小。"""
    # 位置 t 预测位置 t+1，末尾的 logits 没有对应 target。
    # [B, L, V] -> [B, L-1, V]。log p[b,t,v] = z[b,t,v] - logsumexp_v(z[b,t,v])。
    log_probs = logits[:, :-1].log_softmax(dim=-1)
    # target ids [B, L] -> [:, 1:, None] [B, L-1, 1]。
    # gather 只取真实 token，[B, L-1, V] -> [B, L-1, 1] -> squeeze [B, L-1]。
    return log_probs.gather(-1, input_ids[:, 1:, None]).squeeze(-1)


def sequence_log_probs(logits, input_ids, mask):
    # mask 和选中的 log-prob 都为 [B, L-1]。无效位置清零，沿 token 轴求和得到 [B]。
    # log π(y|x) = Σ_{t∈completion} log π(y_t|x, y_{<t})。
    return token_log_probs(logits, input_ids).masked_fill(~mask, 0).sum(-1)


if __name__ == "__main__":
    # 一条序列 [1, 4]，前两个 token 是 prompt，最后两个是 completion。
    ids = torch.tensor([[0, 1, 0, 1]])
    # [1, 4, 2]。用正权重 w 的 log 作 logits，则 softmax(z)_v = w_v / Σ_j w_j。
    logits = torch.tensor([[[1.0, 3.0], [4.0, 1.0], [1.0, 2.0], [1.0, 1.0]]]).log()
    # 两份 [1, 4] 的标记对齐 next-token targets 后得到 [1, 3]。
    mask = completion_mask(torch.ones_like(ids, dtype=torch.bool), torch.tensor([[0, 0, 1, 1]]).bool())
    # 三个 target token 各取一个 log-prob，结果 [1, 3]。
    token_scores = token_log_probs(logits, ids)
    # 仅对后两个有效 token 求和，[1, 3] -> [1]。
    seq_score = sequence_log_probs(logits, ids, mask)
    # exp 不改变 [1, 3]，将三个所选 log-prob 还原为手算概率。
    torch.testing.assert_close(token_scores.exp(), torch.tensor([[0.75, 0.8, 2 / 3]]))
    # [1]。联合概率为 0.8 * 2/3，取 log 后和输出比较。
    torch.testing.assert_close(seq_score, torch.tensor([math.log(0.8 * 2 / 3)]))
    # exp 保留 [1, 3] 和 [1]，分别打印 token 与整条回答的概率。
    print("Token probabilities and completion probability:", token_scores.exp().tolist(), seq_score.exp().tolist())
