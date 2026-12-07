"""Network bodies shared by the families: a plain MLP and a monotone scalar map.

Every module a family persists records the ``arguments`` it was built with, so an artifact rebuilds the same
architecture before loading its weights (:mod:`learn_lab.deep.artifact`). Each owner registers such a module
into :data:`MODULES` with :func:`rebuildable`, private classes included, so the artifact imports no private name.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Final

import torch
from torch import nn

from learn_lab.errors import refuse

__all__ = ['ACTIVATIONS', 'MLP', 'MODULES', 'InputScale', 'MonotoneScalar', 'rebuildable']

#: The modules an artifact may rebuild, by name; each owner fills its rows with :func:`rebuildable`.
MODULES: Final[dict[str, type[nn.Module]]] = {}


def rebuildable(name: str) -> Callable[[type[nn.Module]], type[nn.Module]]:
    """Register the decorated module class in :data:`MODULES` under *name*; a name registered twice is refused."""

    def register(cls: type[nn.Module]) -> type[nn.Module]:
        if name in MODULES:
            refuse(f'{name!r} is already the rebuildable {MODULES[name].__qualname__}')
        MODULES[name] = cls
        return cls

    return register


#: The activations a persisted MLP may name.
ACTIVATIONS: Final = {'tanh': nn.Tanh, 'silu': nn.SiLU, 'gelu': nn.GELU}


class InputScale(nn.Module):
    """``x * s``, one learned factor per input coordinate, starting at 1."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


@rebuildable('MLP')
class MLP(nn.Sequential):
    """``widths[0] -> ... -> widths[-1]``, *activation* between layers, linear output. Smooth by default (PINN).

    ``input_scale`` puts a learned per-coordinate factor (:class:`InputScale`) before the first layer: the net can
    steepen itself along a coordinate where its target turns sharply. Measured on a saturating steel bar (motronics,
    2026-11-11): max|dB| 2.24/2.03/1.55e-2 T on seeds 0/1/2 against 2.91/2.15/2.20e-2 T without it.
    """

    def __init__(self, widths: Sequence[int], *, activation: str = 'tanh', input_scale: bool = False) -> None:
        if activation not in ACTIVATIONS:
            refuse(f'an MLP activation is one of {list(ACTIVATIONS)}, got {activation!r}')
        widths = tuple(int(w) for w in widths)
        layers: list[nn.Module] = [InputScale(widths[0])] if input_scale else []
        for i, (a, b) in enumerate(itertools.pairwise(widths)):
            layers.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                layers.append(ACTIVATIONS[activation]())
        super().__init__(*layers)
        self.arguments = {'widths': widths, 'activation': activation, 'input_scale': bool(input_scale)}


@rebuildable('MonotoneScalar')
class MonotoneScalar(nn.Module):
    """``f: R -> R`` strictly increasing BY CONSTRUCTION, able to bend both ways.

    ``f(x) = a x + sum_j c_j S(w_j x + b_j) + sum_j d_j R(v_j x + e_j)`` with ``S = tanh`` (saturating, concave
    knees) and ``R = softplus`` (ramps, convex knees); ``a, c, w, d, v > 0`` via softplus, so
    ``f'(x) >= a > 0`` everywhere -- a learned law whose derivative a Newton solver can trust.
    ``odd=True`` pairs every unit with its mirror (``S(wx+b) + S(wx-b)``, ``R(vx+e) - R(-vx+e)``), making
    ``f(-x) = -f(x)`` exactly (B-H through the origin). Inputs are expected scaled to about ``[-1, 1]``;
    the ramps' knees start spread over that interval.
    """

    def __init__(self, hidden: int = 16, *, odd: bool = True) -> None:
        super().__init__()
        self.arguments = {'hidden': hidden, 'odd': odd}
        self.odd = odd
        knots = torch.linspace(0.0, 1.0, hidden) if odd else torch.linspace(-1.0, 1.0, hidden)
        self.raw_slope = nn.Parameter(torch.tensor(-2.0))
        self.raw_s_weight = nn.Parameter(torch.full((hidden,), 1.0))
        self.raw_s_scale = nn.Parameter(torch.full((hidden,), -3.0))
        self.s_bias = nn.Parameter(-knots.clone())
        self.raw_r_weight = nn.Parameter(torch.full((hidden,), 2.0))
        self.raw_r_scale = nn.Parameter(torch.full((hidden,), -3.0))
        self.r_bias = nn.Parameter(-2.0 * knots)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sp = nn.functional.softplus
        x1 = x.unsqueeze(-1)
        w, v = sp(self.raw_s_weight), sp(self.raw_r_weight)
        if self.odd:
            s = torch.tanh(w * x1 + self.s_bias) + torch.tanh(w * x1 - self.s_bias)
            r = sp(v * x1 + self.r_bias) - sp(-v * x1 + self.r_bias)
        else:
            s, r = torch.tanh(w * x1 + self.s_bias), sp(v * x1 + self.r_bias)
        return sp(self.raw_slope) * x + (sp(self.raw_s_scale) * s).sum(-1) + (sp(self.raw_r_scale) * r).sum(-1)
