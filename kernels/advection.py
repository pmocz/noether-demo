"""Upwind advection on a periodic grid.

The update is a difference of face fluxes, so every cell's outflow is its neighbour's
inflow. Noether proves the consequences for every grid size `n`.
"""

import jax.numpy as jnp

from noether import Conserves, Equivariant, Linear, prove, shift, sum


@prove(
    Conserves(sum, of="u"),
    Equivariant(under=shift(1), in_="u"),
    Linear(in_="u"),
    shapes={"u": "n", "c": ()},
)
def advect(u, c):
    """One upwind step of `u_t + a u_x = 0`, with `c = a dt / dx`."""
    flux = c * u
    return u - (flux + jnp.roll(flux, 1))
