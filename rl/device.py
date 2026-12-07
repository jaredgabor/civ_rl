"""Device selection shared by production RL trainers."""

import torch

DEVICE_CHOICES = ("cpu", "mps")


def resolve_device(device: str) -> str:
    if device not in DEVICE_CHOICES:
        raise ValueError(f"device must be one of {DEVICE_CHOICES}")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is unavailable to this process")
    return device


def check_finite_training_state(model) -> None:
    """Fail before saving a checkpoint with invalid policy or optimizer values."""
    for name, value in model.policy.state_dict().items():
        if not torch.isfinite(value).all().item():
            raise FloatingPointError(f"nonfinite policy tensor: {name}")
    for state in model.policy.optimizer.state.values():
        for name, value in state.items():
            if (
                isinstance(value, torch.Tensor)
                and not torch.isfinite(value).all().item()
            ):
                raise FloatingPointError(f"nonfinite optimizer tensor: {name}")
