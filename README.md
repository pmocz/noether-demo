# noether-demo

Proving properties of JAX kernels in GitHub CI with [Noether](https://github.com/pmocz/noether).

The kernels in `kernels/` are ordinary JAX. Each one declares the properties it should have,
and on every push and pull request CI turns those declarations into Lean theorems and proves
them, for every grid size `n`, not just the sizes a test happens to try.

```python
@prove(
    Conserves(sum, of="u"),
    Equivariant(under=shift(1), in_="u"),
    Linear(in_="u"),
    shapes={"u": "n", "c": ()},
)
def advect(u, c):
    flux = c * u
    return u - (flux - jnp.roll(flux, 1))
```

## What is proved

| Kernel | Property | How |
|---|---|---|
| `advect` | conserves `sum(u)`, shift-equivariant, linear in `u` | automatic |
| `diffuse` | conserves `sum(u)`, shift-equivariant, linear in `u` | automatic |
| `diffusion_step` | conserves `sum(u)`; keeps `u >= 0`, for `0 <= k <= 1/2` | automatic |
| `diffusion_step` | maximum principle, for `0 <= k <= 1/2` | hand proof in `lean/Noether/Proofs/DiffusionStep.lean` |
| `run_diffusion` | 100 steps conserve `sum(u)` and keep `u >= 0`, for `0 <= k <= 1/2` | from `diffusion_step`'s theorems |
| `clamp_unit` | idempotent, keeps `u >= 0` | automatic |
| `advect_sign_slip` | conserves `sum(u)`: **false**, must fail | negative control |
| `diffusion_step_past_cfl` | keeps `u >= 0` for `k <= 1`: **false**, must fail | negative control |

`run_diffusion` calls `diffusion_step` in a loop. Its proofs never look inside
`diffusion_step`: Lean imports what `diffusion_step` was proved to satisfy and lifts it from
one step to all 100 by induction. The loop's proof stays the size of the loop's own code.

The two negative controls in `kernels/broken.py` carry `expect_fail`. CI passes while they
fail and fails if either ever proves, which would mean the prover had stopped telling true from
false.

`tests/` holds ordinary numerical tests beside the proofs, at one grid size.

## What CI does

`.github/workflows/noether.yml`:

1. Installs Lean and restores Mathlib from the cache, or downloads its prebuilt build.
2. Runs the numerical tests.
3. Runs `noether emit --check kernels`, which fails if a kernel's generated theorem differs
   from the one committed in `lean/Noether/Generated/`. A change to what a kernel proves shows
   up in the pull request's diff, as Lean.
4. Runs `noether check --github kernels`. A failing kernel gets an annotation in the pull
   request, and the job summary carries the results table and the trust ledger.

Proof results are cached in `.noether/` between runs, keyed on each theorem's statement, the
definitions it uses, the Noether library and the toolchain. A theorem nothing has touched is
not proved again: a change to one kernel re-proves that kernel only, and an edit that does
not change what JAX computes (a comment, a renamed variable) re-proves nothing. Once a week CI
re-proves everything with the cache off.

## Try it

Open a pull request with one of these changes and watch the check:

- **Rename a variable** in `advect`, say `flux` to `f`. JAX lowers it to the same program, so
  the theorem is unchanged and the proof comes from the cache.
- **Flip a sign**: change `flux - jnp.roll(flux, 1)` to `flux + jnp.roll(flux, 1)`. The
  drift check fails, because the theorem changed. Run `noether emit kernels`, commit
  `lean/Noether/Generated/`, and the proof step fails with an annotation on `advect` saying
  conservation no longer holds. The numerical test of the total catches this one too, on its
  64 cells.
- **Loosen the stability bound** in `diffusion.py` to `le(k, 1.0)`. The numerical tests still
  pass: they try `k = 0.25` and `0.3`, where the scheme is fine. The proofs cover every `k` the
  assumptions allow, so positivity fails, and the hand proof of the maximum principle is
  reported as stale, because it was written for the old statement.

- **Reorder `diffusion_step`'s sum**, say to
  `k * jnp.roll(u, 1) + (1 - 2 * k) * u + k * jnp.roll(u, -1)`. Its theorems are re-proved,
  and `run_diffusion`'s stay cached: they depend on what `diffusion_step` is proved to do, not
  on how it is written. Rewrite it as `u + k * (jnp.roll(u, 1) - 2 * u + jnp.roll(u, -1))`
  instead and the automation can no longer prove the step keeps `u >= 0`, so the loop's
  positivity fails with it, though both are still true.

Every check runs even when an earlier one fails, so the pull request shows all of them.

## Running it locally

```bash
uv sync
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh   # if you don't have Lean
(cd lean && lake exe cache get && lake build Noether)
uv run pytest
uv run noether check --ledger kernels
```

## How this repo was set up

```bash
uv add jax "noether @ git+https://github.com/pmocz/noether"
uv run noether init            # copies Noether's Lean project into lean/ and fetches Mathlib
uv run noether check kernels   # writes lean/Noether/Generated/, and a stub for anything unproved
```

Commit `lean/` except `lean/.lake/`. After upgrading noether, run `noether init` again: it
updates the copy of Noether's library in `lean/` and leaves your theorems and hand proofs alone.
