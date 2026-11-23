# SPDX-License-Identifier: Apache-2.0
"""Inkling 2's router selection through a backend's fused kernel.

The model's router takes the top k of sigmoid(logits) + bias, gathers the
selected scores (a one-hot select) and renormalizes them, then masks padding
rows; a backend with a fused kernel (libtt on Tenstorrent) replaces these
functions.
"""

from typing import Optional

import torch


def supports_route(tokens: int, num_experts: int, top_k: int) -> bool:
    """Whether route_tpu runs a router of this size. Never here."""
    return False


def route_tpu(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    scale: float,
    num_valid: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights [T, k] fp32, ids [T, k] int32) for logits [T, E] fp32: the top k
    of sigmoid(logits) + bias, best first, weights the selected sigmoid scores
    renormalized times scale; rows from num_valid on get weight 0 and id -1.
    See supports_route."""
    raise NotImplementedError("no fused router kernel on this backend")
