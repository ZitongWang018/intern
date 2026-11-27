import torch


def completion_mask(attention_mask, is_completion):
    """Both inputs are boolean [B, L]. Mark the sampled EOS as completion."""
    return attention_mask[:, 1:] & is_completion[:, 1:]


def masked_mean(values, mask, dim=None):
    total = values.masked_fill(~mask, 0).sum(dim=dim)
    return total / mask.sum(dim=dim).clamp_min(1)


def response_mean(values, mask):
    per_response = masked_mean(values, mask, dim=-1)
    return masked_mean(per_response, mask.any(dim=-1))


if __name__ == "__main__":
    attention = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    response = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 1, 0, 0]], dtype=torch.bool)
    mask = completion_mask(attention, response)
    values = torch.tensor([[99.0, 99.0, 1.0, 3.0], [99.0, 8.0, 99.0, 99.0]])
    torch.testing.assert_close(masked_mean(values, mask), torch.tensor(4.0))
    torch.testing.assert_close(response_mean(values, mask), torch.tensor(5.0))
    torch.testing.assert_close(response_mean(values, torch.zeros_like(mask)), torch.tensor(0.0))
    print("Token mean and response mean:", 4.0, 5.0)
