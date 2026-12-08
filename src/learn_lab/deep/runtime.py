"""Where and in what precision a family computes: one device, one dtype, one seed per fit.

``device='auto'`` is CUDA when present (native Windows and Linux alike), else CPU. Physics fits checked
against an adjoint or an FEA golden run ``float64``; data-driven fits may run ``float32``.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from learn_lab.errors import refuse

__all__ = ['Runtime', 'initialized']

_DTYPES = {'float32': torch.float32, 'float64': torch.float64}


@dataclass(frozen=True, slots=True)
class Runtime:
    device: str = 'auto'
    dtype: Literal['float32', 'float64'] = 'float64'
    seed: int = 0

    def __post_init__(self) -> None:
        if self.dtype not in _DTYPES:
            refuse(f'a runtime dtype is one of {list(_DTYPES)}, got {self.dtype!r}')
        if self.device not in {'auto', 'cpu'} and not self.device.startswith('cuda'):
            refuse(f"a runtime device is 'auto', 'cpu' or 'cuda[:n]', got {self.device!r}")
        if self.device.startswith('cuda') and not torch.cuda.is_available():
            refuse(f'{self.device} was asked for but this torch sees no CUDA device')

    @property
    def torch_device(self) -> torch.device:
        if self.device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(self.device)

    @property
    def torch_dtype(self) -> torch.dtype:
        return _DTYPES[self.dtype]

    def generator(self) -> torch.Generator:
        """A generator seeded for this fit on its device; the fit's only randomness."""
        return torch.Generator(device=self.torch_device).manual_seed(self.seed)

    def tensor(self, array: np.ndarray, *, grad: bool = False) -> torch.Tensor:
        out = torch.as_tensor(np.asarray(array, dtype=float), dtype=self.torch_dtype, device=self.torch_device)
        return out.requires_grad_(grad)

    def seeded(self) -> torch.Generator:
        """Make the fit reproducible: select deterministic kernels and return its initialization generator.

        Initialization draws from the returned CPU generator (seeded by :attr:`seed`), never torch's global
        stream: build each module through :func:`initialized`, and hand a generator to every draw that takes one
        (a fit's data draws use :meth:`generator`). Two fits never perturb each other's stream or the caller's.

        Training-process exception (toolchain D158): a seed alone does not fix a CUDA result -- scatter sums
        (``index_add_``) accumulate in a nondeterministic order, which moved a GNN's held-out error across its bar
        between runs -- so this also flips two PROCESS-level switches: ``torch.use_deterministic_algorithms`` and,
        when absent, ``CUBLAS_WORKSPACE_CONFIG`` (cuBLAS needs its workspace declared before its first call).
        They run only here, when a fit asks for determinism, never at import.
        """
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True, warn_only=True)
        return torch.Generator().manual_seed(self.seed)


def initialized[M: torch.nn.Module](generator: torch.Generator, build: Callable[[], M]) -> M:
    """The module *build* returns, its initial weights drawn from *generator*, which advances past the draws.

    torch's module constructors (``nn.Linear.reset_parameters``, the ``nn.init`` calls inside them) take no
    generator, so this is the one seeded-global piece: *build* runs on torch's global CPU stream inside a fork
    set to *generator*'s state, and the caller's stream is restored after.
    """
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(generator.get_state())
        module = build()
        generator.set_state(torch.random.get_rng_state())
    return module


def numpy(tensor: torch.Tensor) -> np.ndarray:
    """A detached float64 numpy copy -- the only way a tensor leaves a family."""
    return tensor.detach().to('cpu', torch.float64).numpy()
