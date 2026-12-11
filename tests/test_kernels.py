"""Ordinary numerical tests, at one grid size and a few inputs. Noether's theorems cover
every grid size and every input; these check that the kernels do what their names say."""

import jax
import jax.numpy as jnp
import numpy as np

from kernels.advection import advect
from kernels.diffusion import diffuse, diffusion_step, run_diffusion
from kernels.limiter import clamp_unit

jax.config.update("jax_enable_x64", True)
U = jnp.asarray(np.random.default_rng(0).uniform(0.0, 1.0, 64))


def test_advection_moves_a_pulse_downstream():
    pulse = jnp.zeros(64).at[10].set(1.0)
    out = pulse
    for _ in range(20):
        out = advect(out, 0.5)
    assert 18 <= int(jnp.argmax(out)) <= 22


def test_advection_and_diffusion_keep_the_total():
    np.testing.assert_allclose(advect(U, 0.4).sum(), U.sum())
    np.testing.assert_allclose(diffuse(U, 0.3).sum(), U.sum())


def test_both_forms_of_the_diffusion_step_agree():
    np.testing.assert_allclose(diffuse(U, 0.3), diffusion_step(U, 0.3))


def test_diffusion_flattens():
    assert diffusion_step(U, 0.25).std() < U.std()


def test_a_diffusion_run_keeps_the_total_and_the_sign():
    out = run_diffusion(U, 0.4)
    np.testing.assert_allclose(out.sum(), U.sum())
    assert out.min() >= 0.0


def test_clamp_lands_in_the_unit_interval():
    out = clamp_unit(jnp.array([-0.5, 0.25, 1.5]))
    np.testing.assert_allclose(out, [0.0, 0.25, 1.0])
