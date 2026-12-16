from typing import TypeAlias
from functools import partial
from types import FunctionType
from torch import nn, Tensor

FunctionAndPartial: TypeAlias = FunctionType | partial
CallableTypes: TypeAlias = FunctionAndPartial | nn.Module
TensorOrDict: TypeAlias = Tensor | dict
NullableDict: TypeAlias = dict | None
NullableStr: TypeAlias = str | None