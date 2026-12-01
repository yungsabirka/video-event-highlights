"""Window-head gradients with one backbone chunk graph alive at a time."""
import torch
from torch.nn import functional as F


def streamed_window(head, jobs, padded, target, feature_dim, embed, adapt, scale=1., backward=None):
    if scale <= 0 or not torch.isfinite(torch.tensor(scale)):
        raise ValueError("Expected positive gradient scale")
    device = next(head.parameters()).device
    features = torch.zeros(len(padded), feature_dim, device=device)
    with torch.no_grad():
        for start, end, data in jobs:
            value = embed(data)
            if value.shape != (end - start, feature_dim) or not torch.isfinite(value).all():
                raise ValueError("Invalid streamed embedding")
            features[start:end] = value
    leaf = features.detach().requires_grad_(adapt)
    logits = head(leaf[None], padded[None].to(device))
    loss = F.binary_cross_entropy_with_logits(logits, logits.new_tensor([[float(target)]]))
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite streamed window loss")
    (loss * scale).backward()
    messages = []
    if adapt:
        gradient = leaf.grad.detach()
        if not torch.isfinite(gradient).all():
            raise ValueError("Nonfinite embedding gradient")
        for start, end, data in jobs:
            value = embed(data)
            surrogate = (value * gradient[start:end]).sum()
            result = backward(surrogate) if backward else surrogate.backward()
            if result:
                messages.extend(result)
    return float(loss.detach()), messages
