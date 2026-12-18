from typing import Any

from torch import nn, Tensor
from ..utils.utils import handle_device

class DeviceTransFE(nn.Module):
    def __init__(self, device, **kwargs: Any):
        super().__init__()
        self.device = handle_device(device)

    def forward(self, x_batch: Tensor | dict, y_batch: Tensor | dict, **kwargs) -> dict:
        x_batch = self.recursive_transfer(x_batch)
        y_batch = self.recursive_transfer(y_batch)
        return {"x_batch": x_batch, "y_batch": y_batch}

    def recursive_transfer(self, data: Any) -> Any:
        if isinstance(data, Tensor):
            return data.to(self.device, non_blocking=True)
        if isinstance(data, list):
            return [self.recursive_transfer(v) for v in data]
        if isinstance(data, tuple):
            return tuple(self.recursive_transfer(v) for v in data)
        if isinstance(data, dict):
            return {k: self.recursive_transfer(v) for k, v in data.items()}
        return data