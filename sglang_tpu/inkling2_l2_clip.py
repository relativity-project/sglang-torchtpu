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
) -> torch.Tensor:
    """[T, N] in x's dtype: v = x * scale (fp32 [N]), then each group of `group`
    columns times min(1, threshold / sqrt(sum(v^2) + eps^2)), times row_scale
    (fp32 [T]) per row. See supports_l2_clip."""
    raise NotImplementedError("no fused L2 clip kernel on this backend")
