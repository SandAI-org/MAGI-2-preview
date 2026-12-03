# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Construction-scoped attention providers, without importing GPU backends.

Providers replace only the post-RoPE attention/CP boundary. They own the
forward and inverse CP exchange and return the original local token/head
layout. Native modality permutation, gating, routing, weights, and sampling
remain outside this interface. Factories must not introduce model parameters.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch


class PreviewAttention(Protocol):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        cp_split_sizes: torch.Tensor,
        attn_softcap: float,
        attn_sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return [local_tokens, heads, head_dim] from official [1, local_tokens, heads, head_dim] QKV."""
        ...


class RefinerAttention(Protocol):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cp_split_sizes: list[int],
        q_ranges: torch.Tensor | None = None,
        k_ranges: torch.Tensor | None = None,
        attn_type_map: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        auto_range_merge: bool = False,
        sparse_load: bool = False,
    ) -> torch.Tensor:
        """Return the local token/head layout, preserving the supplied sparse-range semantics."""
        ...


PreviewFactory = Callable[[object], PreviewAttention]
RefinerFactory = Callable[[object], RefinerAttention]


@dataclass(frozen=True)
class _Factories:
    preview: PreviewFactory | None = None
    refiner: RefinerFactory | None = None


_FACTORIES: ContextVar[_Factories | None] = ContextVar("magi2_attention_factories", default=None)


@contextmanager
def attention_factories(
    *, preview: PreviewFactory | None = None, refiner: RefinerFactory | None = None
) -> Iterator[None]:
    """Capture providers on Attention construction, restoring the previous scope on exit.

    ``None`` selects the native implementation for that stage. Scope this
    context around pipeline/model construction, not merely around forward.
    A provider is captured per Attention instance, so later scopes do not
    change already constructed models. Nested scopes explicitly select both
    stages and restore the enclosing selection, including on exceptions.
    """
    for name, factory in (("preview", preview), ("refiner", refiner)):
        if factory is not None and not callable(factory):
            raise TypeError(f"{name} attention factory must be callable or None")
    token = _FACTORIES.set(_Factories(preview, refiner))
    try:
        yield
    finally:
        _FACTORIES.reset(token)


def build_preview_attention(config: object) -> PreviewAttention | None:
    factories = _FACTORIES.get()
    factory = None if factories is None else factories.preview
    if factory is None:
        return None
    backend = factory(config)
    if not callable(backend):
        raise TypeError("preview attention factory must return a callable")
    return backend


def build_refiner_attention(config: object) -> RefinerAttention | None:
    factories = _FACTORIES.get()
    factory = None if factories is None else factories.refiner
    if factory is None:
        return None
    backend = factory(config)
    if not callable(backend):
        raise TypeError("refiner attention factory must return a callable")
    return backend


def is_hopper_device(device: object = None) -> bool:
    """Recognize the pinned FA3's SM90 target, not every architecture newer than it."""
    import torch

    if device is not None and torch.device(device).type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    return tuple(torch.cuda.get_device_capability(device)) == (9, 0)


def require_hopper_device(device: object) -> None:
    if not is_hopper_device(device):
        raise NotImplementedError(
            "The native MAGI-2 Preview FA3 backend targets SM90. "
            "Construct the model with an explicit compatible Preview attention factory on this device."
        )
