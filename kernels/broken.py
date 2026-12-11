"""Negative controls: plausible kernels that do not have the property claimed of them.

A checker that proves everything proves nothing. Each claim here is false, and `expect_fail`
says so: the CI run passes while these fail, and fails if one of them ever proves.
"""

import jax.numpy as jnp

from noether import Conserves, Preserves, ge, le, prove, sum


@prove(Conserves(sum, of="u"), shapes={"u": "n", "c": ()}, expect_fail=["conserves sum(u)"])
def advect_sign_slip(u, c):
    """`+` where the flux difference needs `-`: it runs, and it leaks mass."""
    flux = c * u
    return u - (flux + jnp.roll(flux, 1))


@prove(
    Preserves("nonneg", of="u"),
    shapes={"u": "n", "k": ()},
    assume=[lambda k: ge(k, 0.0), lambda k: le(k, 1.0)],
    expect_fail=["preserves nonneg(u)"],
)
def diffusion_step_past_cfl(u, k):
    """The diffusion step with `k` allowed up to 1: past 1/2 the centre weight goes negative."""
    return (1 - 2 * k) * u + k * jnp.roll(u, 1) + k * jnp.roll(u, -1)
