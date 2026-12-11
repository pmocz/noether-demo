"""Explicit heat equation on a periodic grid.

Conservation holds for any `k`. Positivity and the maximum principle hold only under the
stability condition `0 <= k <= 1/2`, so the kernel assumes it, and the assumption appears on
the theorems and in the trust ledger.
"""

import jax
import jax.numpy as jnp

from noether import Conserves, Equivariant, Linear, MaximumPrinciple, Preserves, ge, le, prove
from noether import shift, sum

STABLE = [lambda k: ge(k, 0.0), lambda k: le(k, 0.5)]
STEPS = 100


@prove(
    Conserves(sum, of="u"),
    Equivariant(under=shift(1), in_="u"),
    Linear(in_="u"),
    shapes={"u": "n", "k": ()},
)
def diffuse(u, k):
    """One forward-Euler step of `u_t = D u_xx`, with `k = D dt / dx**2`."""
    flux = k * (u - jnp.roll(u, 1))
    return u + (jnp.roll(flux, -1) - flux)


@prove(
    Conserves(sum, of="u"),
    Preserves("nonneg", of="u"),
    MaximumPrinciple(of="u"),
    shapes={"u": "n", "k": ()},
    assume=STABLE,
)
def diffusion_step(u, k):
    """The same step, written as a weighted average of each cell and its neighbours."""
    return (1 - 2 * k) * u + k * jnp.roll(u, 1) + k * jnp.roll(u, -1)


@prove(
    Conserves(sum, of="u"),
    Preserves("nonneg", of="u"),
    shapes={"u": "n", "k": ()},
    assume=STABLE,
)
def run_diffusion(u, k):
    """`STEPS` steps of `diffusion_step`.

    Proved from `diffusion_step`'s theorems alone: Lean sees `diffusion_step` only through
    what it was proved to satisfy, and lifts each property from one step to the whole loop.
    """
    out, _ = jax.lax.scan(lambda v, _: (diffusion_step(v, k), None), u, None, length=STEPS)
    return out
