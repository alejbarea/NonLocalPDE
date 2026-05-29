"""
Cross-check NonLocalPDE's FMM-accelerated convolution against pyfmmlib's
particle-form 2D Laplace FMM and against a numpy O(N^2) direct sum.

Setup:
  * particles placed at NonLocalPDE mesh vertices on [0,1]^2;
  * unit charges (so the test vector ``U = ones``);
  * 2D Laplace Green's-function kernel ``K(r) = log(1/r)``.

Three potentials are computed at every source location and compared:

  1. ``pot_direct[i] = sum_{j != i} log(1/r_ij) * q_j`` — numpy O(N^2) ground
     truth (skips the i = j singularity).
  2. ``pot_pyfmm[i]`` — pyfmmlib `lfmm2dparttarg` (FMM, near-exact precision).
  3. ``pot_nl[i]`` — NonLocalPDE's FMM-assembled convolution matrix vector
     product, mass-lumped to a pointwise estimate at vertex i.

For the comparison NonLocalPDE uses a smoothed log kernel
``K(r) = -0.5 * log(r^2 + delta^2)`` (delta small) so the FE quadrature stays
finite when source and target lie in the same element. The constant offset
between pyfmmlib's pairwise-exclusion sum and the FE integral cancels by
centring both signals before computing the relative error.

Outputs one figure with two scatter panels (pyfmmlib FMM vs numpy direct,
NonLocalPDE vs numpy direct) and a relative-error table.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from _shared import apply_style, ensure_output_dirs

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    assemble_mass_matrix,
)
from nonlocalpde.fe import assemble_convolution_matrix_fmm

import pyfmmlib  # _shared has already registered the mingw DLL directory


SMOOTHING_DELTA = 1e-3


def smoothed_log_kernel(dx, dy):
    """K(r) = 0.5 * log(r^2 + delta^2)  ~  log(r) for r >> delta.

    Sign chosen to match pyfmmlib's 2D Laplace potential convention
    ``pot[i] = sum_{j != i} log(|x_i - x_j|) * q_j``.
    """
    return 0.5 * np.log(dx * dx + dy * dy + SMOOTHING_DELTA * SMOOTHING_DELTA)


def _direct_log_potential(sources_2xN: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """O(N^2) ground truth: pot[i] = sum_{j != i} log(r_ij) * q_j.

    Sign convention matches pyfmmlib's 2D Laplace potential.
    """
    pts = sources_2xN.T  # (N, 2)
    diffs = pts[:, None, :] - pts[None, :, :]
    r2 = np.sum(diffs * diffs, axis=2)
    np.fill_diagonal(r2, 1.0)            # avoid log(0) on the i = j entry
    log_r = 0.5 * np.log(r2)
    np.fill_diagonal(log_r, 0.0)         # exclude self-term
    return log_r @ charges


def _pyfmm_log_potential(sources_2xN: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """pyfmmlib's 2D Laplace FMM, ``lfmm2dparttarg``, with no separate targets."""
    N = sources_2xN.shape[1]
    iprec = 5  # 15-digit precision (essentially exact)
    ifcharge = 1
    ifdipole = 0
    ifpot, iffld, ifhess = 1, 0, 0
    dipstr = np.zeros(N, dtype=np.complex128)
    dipvec = np.zeros((2, N), dtype=np.float64)
    target = np.zeros((2, 1), dtype=np.float64)  # one dummy target

    out = pyfmmlib.lfmm2dparttarg(
        iprec,
        np.ascontiguousarray(sources_2xN, dtype=np.float64),
        ifcharge,
        np.ascontiguousarray(charges, dtype=np.complex128),
        ifdipole, dipstr, dipvec,
        ifpot, iffld, ifhess,
        1,                          # ntarget
        target,
        0,                          # ifpottarg
        np.zeros(1, dtype=np.complex128),
        0,                          # iffldtarg
        np.zeros((2, 1), dtype=np.complex128),
        0,                          # ifhesstarg
        np.zeros((3, 1), dtype=np.complex128),
    )
    ier = out[0]
    pot = out[1]
    if ier != 0:
        raise RuntimeError(f"pyfmmlib returned ier = {ier}")
    return np.real(pot)


def _nl_lumped_potential(fe, M, A_fmm):
    """NonLocalPDE: A_fmm @ U with U = ones, lumped to a pointwise quantity."""
    U = np.ones(fe.num_dofs)
    Av = (A_fmm @ U).real
    M_diag = np.asarray(M.sum(axis=1)).ravel()  # row-sum mass lumping
    return Av / np.maximum(M_diag, 1e-30)


def _relative_error_centered(a: np.ndarray, b: np.ndarray) -> float:
    """Relative L2 error after removing the constant offset between two signals."""
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = max(np.linalg.norm(b_c), 1e-30)
    return float(np.linalg.norm(a_c - b_c) / denom)


def run() -> dict:
    apply_style()
    _, figures_dir = ensure_output_dirs()

    tri_mesh = TriangleMesh(generate_mesh([[0, 0], [1, 0], [1, 1], [0, 1]],
                                           max_area=0.003))
    fe = P1Space(tri_mesh)
    N = fe.num_dofs

    sources = np.ascontiguousarray(fe.mesh.vertices.T, dtype=np.float64)

    # FE-particle correspondence: u(y) = 1 everywhere (so U_j = 1 in P1 coeffs)
    # corresponds to point charges q_j = lumped mass weight w_j = integral phi_j
    # at each vertex. With this weighting both sums approximate the same
    # continuous integral  I(x) = integral K(x - y) dy.
    M = assemble_mass_matrix(fe, quadrature_order=3)
    M_diag = np.asarray(M.sum(axis=1)).ravel()  # row-sum mass lumping
    charges = M_diag.copy()
    charges_c = charges.astype(np.complex128)

    pot_direct = _direct_log_potential(sources, charges)
    pot_pyfmm = _pyfmm_log_potential(sources, charges_c)

    A_fmm = assemble_convolution_matrix_fmm(
        fe, smoothed_log_kernel, quadrature_order=3, cutoff_multiplier=2.5,
    )
    pot_nl = _nl_lumped_potential(fe, M, A_fmm)

    err_pyfmm = _relative_error_centered(pot_pyfmm, pot_direct)
    err_nl = _relative_error_centered(pot_nl, pot_direct)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    pd_c = pot_direct - pot_direct.mean()
    pf_c = pot_pyfmm - pot_pyfmm.mean()
    pn_c = pot_nl - pot_nl.mean()

    ax = axes[0]
    ax.scatter(pd_c, pf_c, s=10, alpha=0.6, color="C0",
               label=f"rel L2 (centred) = {err_pyfmm:.2e}")
    lo, hi = pd_c.min(), pd_c.max()
    ax.plot([lo, hi], [lo, hi], "k--", alpha=0.6, label="y = x")
    ax.set_xlabel("numpy direct  (centred)")
    ax.set_ylabel("pyfmmlib FMM  (centred)")
    ax.set_title(f"pyfmmlib FMM vs numpy direct  (N = {N})")
    ax.legend(loc="best", fontsize=9)

    ax = axes[1]
    ax.scatter(pd_c, pn_c, s=10, alpha=0.6, color="C3",
               label=f"rel L2 (centred) = {err_nl:.2e}")
    lo, hi = pd_c.min(), pd_c.max()
    ax.plot([lo, hi], [lo, hi], "k--", alpha=0.6, label="y = x")
    ax.set_xlabel("numpy direct  (centred)")
    ax.set_ylabel("NonLocalPDE A_fmm . U / M_diag  (centred)")
    ax.set_title("NonLocalPDE FMM (mass-lumped) vs numpy direct")
    ax.legend(loc="best", fontsize=9)

    fig.suptitle("FMM cross-check: pyfmmlib + NonLocalPDE vs numpy direct (log kernel)",
                 y=1.02)
    fig.tight_layout()
    out_path = figures_dir / "fmm_vs_pyfmmlib.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "num_sources": int(N),
        "pyfmm_vs_direct_rel_l2_centred": err_pyfmm,
        "nl_vs_direct_rel_l2_centred": err_nl,
    }


if __name__ == "__main__":
    r = run()
    print(f"figure:                            {r['figure']}")
    print(f"N = {r['num_sources']} sources")
    print(f"pyfmmlib FMM vs numpy direct, centred rel L2: "
          f"{r['pyfmm_vs_direct_rel_l2_centred']:.3e}")
    print(f"NonLocalPDE FMM (mass-lumped) vs numpy direct, centred rel L2: "
          f"{r['nl_vs_direct_rel_l2_centred']:.3e}")
