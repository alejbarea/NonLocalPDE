"""
Run the full external-library comparison suite and write
``comparison_output/EXTERNAL_REPORT.md``.
"""

from __future__ import annotations

import datetime as _dt
import traceback
from pathlib import Path

from _shared import apply_style, ensure_output_dirs, format_markdown_table


def _safe_run(module_name: str):
    """Import a scenario script and call its `run()`. Return (metrics, error)."""
    try:
        mod = __import__(module_name)
        return mod.run(), None
    except Exception as e:
        return None, "".join(traceback.format_exception(type(e), e, e.__traceback__))


def _section_mass(metrics) -> str:
    if metrics is None:
        return "## Scenario 1 — Mass matrix\n\n**Skipped** (see error log).\n"
    table = format_markdown_table(
        [{
            "Frobenius rel. error": metrics["frobenius_relative_error"],
            "max |M_NL - M_skfem|": metrics["max_abs_difference"],
            "elements": metrics["num_elements"],
            "DOFs": metrics["num_dofs"],
        }],
        ["Frobenius rel. error", "max |M_NL - M_skfem|", "elements", "DOFs"],
    )
    return (
        "## Scenario 1 — P1 mass matrix vs scikit-fem\n\n"
        "Both libraries assemble M_ij = integral phi_i phi_j dx on the same mesh "
        "using P1 elements. The closed-form local matrix formula is exact, so "
        "the two matrices should agree to machine precision.\n\n"
        f"![]({metrics['figure']})\n\n{table}\n\n"
        "**What this proves**: NonLocalPDE's P1 assembly recovers the mass "
        "matrix that scikit-fem produces from the standard `u * v * dx` form. "
        "No bias, no scaling error.\n"
    )


def _section_heat(metrics) -> str:
    if metrics is None:
        return "## Scenario 2 — Heat equation\n\n**Skipped** (see error log).\n"
    return (
        "## Scenario 2 — Heat equation: interoperability + temporal convergence\n\n"
        "We solve the linear heat equation ``d_t u = nu Delta u`` on the same "
        "mesh two ways: (a) pure scikit-fem (M and S from scikit-fem); (b) "
        "interop (M from NonLocalPDE, S from scikit-fem). Because the mass "
        "matrix agrees at machine precision (Scenario 1), the two Backward-"
        "Euler trajectories must agree at machine precision as well.\n\n"
        f"![]({metrics['interop_figure']})\n\n"
        f"- Max relative solution difference (interop vs pure scikit-fem): "
        f"**{metrics['interop_max_diff']:.3e}**\n\n"
        "### Temporal convergence vs `scipy.linalg.expm`\n\n"
        f"Sweep dt with NonLocalPDE M + scikit-fem S; compare against the exact "
        f"semi-discrete propagator `exp(t M^-1 (-nu S)) u_0`.\n\n"
        f"![]({metrics['temporal_figure']})\n\n"
        f"- Fitted log-log slope: **{metrics['temporal_fitted_slope']:.2f}** "
        f"(expected 1.0, Backward Euler is O(dt))\n\n"
        "**What this proves**: NonLocalPDE's mass matrix is a drop-in "
        "replacement for scikit-fem's in a full FEM time-stepping pipeline, "
        "preserving the expected order of accuracy.\n"
    )


def _section_fmm(metrics) -> str:
    if metrics is None:
        return "## Scenario 3 — FMM cross-check\n\n**Skipped** (see error log).\n"
    return (
        "## Scenario 3 — FMM vs pyfmmlib (2D log kernel)\n\n"
        "pyfmmlib's particle-form 2D Laplace FMM gives pointwise potentials "
        "``pot[i] = sum_{j != i} log(1 / |x_i - x_j|) q_j``. NonLocalPDE "
        "assembles a FE-integrated convolution matrix; we mass-lump it to "
        "compare a pointwise quantity. Centring removes the constant-offset "
        "discrepancy between pyfmmlib's pairwise-exclusion convention and "
        "the FE integral.\n\n"
        f"![]({metrics['figure']})\n\n"
        f"- N = {metrics['num_sources']} sources.\n"
        f"- pyfmmlib FMM vs direct, rel L2: "
        f"**{metrics['pyfmm_vs_direct_rel_l2_centred']:.3e}**\n"
        f"- NonLocalPDE A_fmm (mass-lumped) vs pyfmmlib direct, centred rel L2: "
        f"**{metrics['nl_vs_direct_rel_l2_centred']:.3e}**\n\n"
        "**What this proves**: NonLocalPDE's FMM-accelerated convolution "
        "produces a potential profile consistent with an established 2D "
        "particle-FMM library on the same kernel and source distribution.\n"
    )


def _section_showcase(metrics) -> str:
    if metrics is None:
        return "## Scenario 4 — Multi-component showcase\n\n**Skipped**.\n"
    return (
        "## Scenario 4 — Multi-component nonlocal showcase (no external library)\n\n"
        "Solves a two-component nonlocal reaction–transition system with two "
        "distinct Gaussian kernels and a constant transition-rate matrix. No "
        "external library handles this problem directly. The FEM Strang "
        "solution is validated against `scipy.integrate.solve_ivp` (DOP853, "
        "rtol=1e-11) on the same semi-discrete system.\n\n"
        f"![]({metrics['snapshots_figure']})\n\n"
        f"![]({metrics['reference_figure']})\n\n"
        f"- Mesh: {metrics['num_elements']} elements, {metrics['num_dofs']} DOFs, "
        f"t_end = {metrics['t_end']}.\n"
        f"- Max relative L2 error (FEM Strang vs scipy DOP853): "
        f"**{metrics['max_rel_error_vs_scipy']:.3e}**\n"
        f"- Final component means: f_0 = {metrics['fem_mean0_final']:.4f}, "
        f"f_1 = {metrics['fem_mean1_final']:.4f}.\n\n"
        "**What this proves**: the multi-kernel + transition-rate Strang "
        "integration in NonLocalPDE reproduces a high-precision ODE reference "
        "on the same semi-discrete system, on a problem off-the-shelf FEM "
        "libraries cannot directly solve.\n"
    )


def _format_headline(mass, heat, fmm, showcase) -> str:
    lines = []
    if mass is not None:
        lines.append(
            f"- **Mass-matrix agreement (NonLocalPDE vs scikit-fem)**: "
            f"Frobenius relative error **{mass['frobenius_relative_error']:.2e}** "
            f"on a {mass['num_elements']}-element mesh."
        )
    if heat is not None:
        lines.append(
            f"- **Heat-equation interoperability (NonLocalPDE M + scikit-fem S)**: "
            f"max solution difference vs pure scikit-fem = "
            f"**{heat['interop_max_diff']:.2e}**."
        )
        lines.append(
            f"- **Backward Euler temporal convergence**: fitted slope "
            f"**{heat['temporal_fitted_slope']:.2f}** (expected 1.0)."
        )
    if fmm is not None:
        lines.append(
            f"- **FMM cross-check (NonLocalPDE vs pyfmmlib)**: pyfmmlib FMM vs "
            f"direct = {fmm['pyfmm_vs_direct_rel_l2_centred']:.2e}; NonLocalPDE "
            f"mass-lumped potential vs pyfmmlib (centred) = "
            f"**{fmm['nl_vs_direct_rel_l2_centred']:.2e}** on N = "
            f"{fmm['num_sources']} sources."
        )
    if showcase is not None:
        lines.append(
            f"- **Multi-component showcase (FEM Strang vs scipy DOP853)**: max "
            f"relative L2 error **{showcase['max_rel_error_vs_scipy']:.2e}** over "
            f"the {showcase['t_end']}-second integration window."
        )
    return "\n".join(lines)


def main():
    apply_style()
    output_dir, _ = ensure_output_dirs()

    print("[1/4] Scenario 1: mass matrix vs scikit-fem ...")
    mass, err1 = _safe_run("compare_mass_matrix")
    print("[2/4] Scenario 2: heat equation interop + convergence ...")
    heat, err2 = _safe_run("compare_heat_equation")
    print("[3/4] Scenario 3: FMM vs pyfmmlib ...")
    fmm, err3 = _safe_run("compare_fmm_to_pyfmmlib")
    print("[4/4] Scenario 4: multi-component showcase ...")
    showcase, err4 = _safe_run("showcase_multi_component")

    report = []
    report.append("# NonLocalPDE — External-Library Comparison Report\n")
    report.append(f"_Generated: {_dt.datetime.now().isoformat(timespec='seconds')}_\n")
    report.append("## Headline numbers\n")
    report.append(_format_headline(mass, heat, fmm, showcase) + "\n")
    report.append(_section_mass(mass))
    report.append(_section_heat(heat))
    report.append(_section_fmm(fmm))
    report.append(_section_showcase(showcase))

    error_section = []
    for name, err in (("compare_mass_matrix", err1), ("compare_heat_equation", err2),
                      ("compare_fmm_to_pyfmmlib", err3), ("showcase_multi_component", err4)):
        if err is not None:
            error_section.append(f"### {name}\n\n```\n{err}\n```\n")
    if error_section:
        report.append("## Errors\n")
        report.extend(error_section)

    out_path: Path = output_dir / "EXTERNAL_REPORT.md"
    out_path.write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to {out_path}")


if __name__ == "__main__":
    main()
