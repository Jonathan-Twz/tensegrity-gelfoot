"""Wrench regression using the state dictionary produced by train.ipynb."""

from math import isqrt
from pathlib import Path

import numpy as np
import torch
from torch import nn


class ResBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, out_features)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(out_features, out_features)
        self.shortcut = (nn.Linear(in_features, out_features)
                         if in_features != out_features else nn.Identity())

    def forward(self, x):
        return self.relu(self.fc2(self.relu(self.fc1(x))) + self.shortcut(x))


class ResNetRegressor(nn.Module):
    def __init__(self, in_dim, out_dim=6, hidden_dim=64, num_blocks=2):
        super().__init__()
        self.res_blocks = nn.Sequential(
            ResBlock(in_dim, hidden_dim),
            *(ResBlock(hidden_dim, hidden_dim) for _ in range(num_blocks - 1)),
        )
        self.fc_out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        return self.fc_out(self.res_blocks(x))


def select_device(requested='auto'):
    available = {'cpu': True, 'cuda': torch.cuda.is_available(),
                 'mps': torch.backends.mps.is_available()}
    if requested == 'auto':
        return torch.device(next(name for name in ('cuda', 'mps', 'cpu') if available[name]))
    if not available.get(requested, False):
        raise ValueError(f'PyTorch device {requested!r} is unavailable; use --device auto or cpu.')
    return torch.device(requested)


def find_checkpoint(path=None):
    if path is not None:
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f'Checkpoint not found: {candidate}')
        return candidate
    root = Path(__file__).resolve().parents[3]
    candidates = sorted({p for directory in ('checkpoints', 'checkpoint')
                         for p in (root / directory).glob('*.pth')})
    preferred = root / 'checkpoints' / 'wrench_regression_model.pth'
    if preferred in candidates:
        return preferred
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError('No .pth checkpoint in checkpoints/ or checkpoint/. Use --checkpoint PATH.')
    raise ValueError('Multiple checkpoints found. Choose one with --checkpoint PATH.')


class WrenchPredictor:
    def __init__(self, checkpoint=None, device='auto'):
        self.path = find_checkpoint(checkpoint)
        self.device = select_device(device)
        # Load CUDA-trained weights on CPU before moving the model to the selected device.
        state = torch.load(self.path, map_location='cpu', weights_only=True)
        try:
            hidden_dim, in_dim = state['res_blocks.0.fc1.weight'].shape
            out_dim = state['fc_out.weight'].shape[0]
            blocks = {int(key.split('.')[1]) for key in state if key.startswith('res_blocks.')}
        except (KeyError, AttributeError, ValueError) as exc:
            raise ValueError('Expected a ResNetRegressor state dictionary from train.ipynb.') from exc
        side = isqrt(in_dim // 2)
        if side < 2 or 2 * side * side != in_dim or out_dim != 6:
            raise ValueError(f'Expected two square shear channels and six outputs; got {in_dim} -> {out_dim}.')
        self.field_size = (side, side)
        self.model = ResNetRegressor(in_dim, out_dim, hidden_dim, len(blocks))
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    def predict(self, vector_field):
        expected = (2, *self.field_size)
        if tuple(vector_field.shape) != expected:
            raise ValueError(f'Checkpoint requires shear shape {expected}, got {tuple(vector_field.shape)}.')
        # Training flattened [u, v] in channel-first order, without normalization.
        x = vector_field.detach().to(device=self.device, dtype=torch.float32).reshape(1, -1)
        with torch.inference_mode():
            prediction = self.model(x).squeeze(0).cpu().numpy()
        if not np.isfinite(prediction).all():
            raise RuntimeError('Wrench inference returned non-finite values.')
        # Match the sign convention used by ROS_wrench_inference.py.
        # Keep small predictions visible instead of applying the ROS 2 N deadband.
        return -prediction
