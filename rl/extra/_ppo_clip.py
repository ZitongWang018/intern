import torch


def clipped_policy_terms(ratio, advantages, clip_low=0.2, clip_high=0.2):
    # DAPO / GSPO both use a clipped surrogate, with optional asymmetric bounds.
    advantages = advantages.detach()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip_low, 1 + clip_high) * advantages
    return -torch.minimum(unclipped, clipped)
