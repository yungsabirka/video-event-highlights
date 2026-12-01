"""Small inference-only batches of unchanged native3D inputs."""

import torch


@torch.inference_mode()
def extract_native_batch_device(model, inputs):
    """Keep results on device. Caller MUST validate before publishing via stager."""
    if not inputs or any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Device extraction requires nonempty inputs and frozen eval')
    device=next(model.parameters()).device
    if isinstance(inputs[0],list):
        batch=[torch.stack([x[i] for x in inputs]).to(device) for i in range(len(inputs[0]))]
    else:
        batch=torch.stack(inputs).to(device)
    result=model.backbone(batch)
    if result.shape!=(len(inputs),model.feature_dim):
        raise ValueError('Invalid batched video embedding shape')
    return result


@torch.inference_mode()
def extract_native_batch(model, inputs):
    if not inputs:
        raise ValueError('Expected at least one native input')
    if len(inputs)==1:
        return model(inputs[0])
    if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Batched extraction requires frozen eval mode')
    device=next(model.parameters()).device
    if isinstance(inputs[0],list):
        # SlowFast may mutate its pathway list. Build a fresh batched list.
        batch=[torch.stack([x[i] for x in inputs]).to(device) for i in range(len(inputs[0]))]
    else:
        batch=torch.stack(inputs).to(device)
    result=model.backbone(batch)
    if result.shape!=(len(inputs),model.feature_dim) or not torch.isfinite(result).all():
        raise ValueError('Invalid batched video embedding')
    return result.cpu()
