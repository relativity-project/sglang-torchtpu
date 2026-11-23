# SPDX-License-Identifier: Apache-2.0
"""Inkling 2's per-head L2 clips through a backend's fused kernel.

The model clips its queries, keys and relative projections per head with a few
element-wise ops around an RMS norm (inkling2._l2_clip); a backend with a fused
kernel (libtt on Tenstorrent) replaces these functions.
"""

from typing import Optional

import torch


def supports_l2_clip(tokens: int) -> bool:
    """Whether l2_clip_tpu runs a call of this many tokens. Never here."""
    return False


def l2_clip_tpu(
    x: torch.Tensor,
    *,
    group: int,
    threshold: float,
    eps: float,
    scale: Optional[torch.Tensor] = None,
    row_scale: Optional[torch.Tensor] = None,
    offset: int = 0,
    width: Optional[int] = None,
    gate: Optional[torch.Tensor] = None,
    gate_offset: int = 0,
) -> torch.Tensor:
    """[T, width] in x's dtype: v = x[:, offset : offset + width] * scale (fp32
    [width]), then each group of `group` columns times min(1, threshold /
    sqrt(sum(v^2) + eps^2)) (none for an infinite threshold), times row_scale
    (fp32 [T]) per row and sigmoid(gate[:, gate_offset : gate_offset + width]).
    See supports_l2_clip."""
    raise NotImplementedError("no fused L2 clip kernel on this backend")
