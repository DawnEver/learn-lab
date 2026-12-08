"""A fit's randomness is its own: initialization draws from the runtime's generator, never the caller's stream.

``Runtime.seeded`` returns the fit's initialization generator; :func:`initialized` builds a module from it. The
caller's global torch stream is the same before and after, two fits of one seed build the same weights, and two
builds from one generator differ (the stream advances). The deterministic-kernel switches are a training-process
exception (toolchain D158): importing the package never flips them.
"""

import os
import subprocess
import sys

import pytest
import torch

from learn_lab.deep.networks import MLP
from learn_lab.deep.runtime import Runtime, initialized

pytestmark = pytest.mark.torch

CPU = Runtime(device='cpu', seed=3)


def _weights(module: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().ravel() for p in module.parameters()])


def test_a_seeded_build_leaves_the_callers_stream_where_it_was() -> None:
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    initialized(CPU.seeded(), lambda: MLP([2, 8, 1]))
    assert torch.equal(torch.random.get_rng_state(), before)


def test_one_seed_builds_the_same_weights_and_the_generator_advances() -> None:
    first = CPU.seeded()
    a, b = initialized(first, lambda: MLP([2, 8, 1])), initialized(first, lambda: MLP([2, 8, 1]))
    again = initialized(CPU.seeded(), lambda: MLP([2, 8, 1]))
    assert torch.equal(_weights(a), _weights(again))
    assert not torch.equal(_weights(a), _weights(b))


def test_importing_the_deep_package_flips_no_process_switch() -> None:
    probe = (
        'import os, torch, learn_lab.deep.artifact, learn_lab.deep.runtime\n'
        "print(torch.are_deterministic_algorithms_enabled(), 'CUBLAS_WORKSPACE_CONFIG' in os.environ)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != 'CUBLAS_WORKSPACE_CONFIG'}
    out = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.split() == ['False', 'False']
