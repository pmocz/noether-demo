"""Clamping a field into a physical range, as a positivity or bounds limiter does."""

import jax.numpy as jnp

from noether import Idempotent, Preserves, prove


@prove(
    Idempotent(of="u"),
    Preserves("nonneg", of="u"),
    shapes={"u": "n"},
)
def clamp_unit(u):
    """Clamp a volume fraction into `[0, 1]`."""
    return jnp.clip(u, 0.0, 1.0)
