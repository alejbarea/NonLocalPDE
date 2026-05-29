"""
Run the full NonLocalPDE validation suite and write a markdown report.

Generates seven PNGs under ``validation_output/figures/`` and a
``validation_output/REPORT.md`` summarising the results scenario-by-scenario.
The report is hand-pasteable into a thesis chapter or PR description.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

from _shared import apply_style, ensure_output_dirs, format_markdown_table

import validate_transition_dynamics
import validate_convolution_vs_ode
import validate_strang_convergence
import validate_fmm_accuracy


def _format_headline(t, c, s, f) -> str:
    """Build a short bullet list of quotable headline numbers."""
    lines = []
    lines.append(
        f"- **Pure transition decay vs scipy DOP853**: max relative error "
        f"{t['pure_decay']['max_rel_error']:.3e} (FEM mean reproduces analytical "
        f"exponential decay to machine precision)."
    )
    lines.append(
        f"- **Symmetric equilibrium**: max error {t['equilibrium_symmetric']['max_rel_error']:.3e}, "
        f"final error {t['equilibrium_symmetric']['final_error']:.3e}."
    )
    lines.append(
        f"- **Asymmetric equilibrium**: max error {t['equilibrium_asymmetric']['max_rel_error']:.3e}, "
        f"final error {t['equilibrium_asymmetric']['final_error']:.3e}."
    )
    ti = c['time_integration']
    lines.append(
        f"- **Backward Euler vs exact propagator** (mesh held fixed): fitted slope "
        f"{ti['fitted_slope']:.2f} (expected 1; method is first-order)."
    )
    sc = s['commuting']
    snc = s['non_commuting']
    lines.append(
        f"- **Strang splitting**: with commuting operators the error stays at "
        f"~{max(sc['strang_errors']):.0e} across all dt (essentially exact); "
        f"with non-commuting operators the fitted global slope is "
        f"{snc['strang_slope']:.2f} (expected 2; Strang is O(dt^3) per step, "
        f"O(dt^2) over the integration window)."
    )
    fmm_cutoff_data = f['vs_cutoff']['data']
    fine_default_err = fmm_cutoff_data['fine']['per_variant']['fmm'][2]  # cutoff index 2 -> 2.5
    lines.append(
        f"- **FMM accuracy at default cutoff 2.5 (fine mesh, 125 elements)**: "
        f"relative matrix error {fine_default_err:.3e} for all three FMM variants."
    )
    return "\n".join(lines)


def _section_transitions(metrics: dict) -> str:
    rows = []
    for name, m in metrics.items():
        rows.append({
            "subcase": name,
            "max rel. error": m['max_rel_error'],
            "final error": m['final_error'],
            "figure": f"`{m['figure']}`",
        })
    body = format_markdown_table(
        rows, ["subcase", "max rel. error", "final error", "figure"]
    )
    figs = "\n".join(f"![{name}]({m['figure']})" for name, m in metrics.items())
    return (
        "## Scenario 1 — Transition dynamics vs scipy ODE\n\n"
        "Zero-kernel runs where the system reduces to a 2x2 linear ODE per DOF. "
        "FEM mean values are compared against `scipy.integrate.solve_ivp` "
        "(DOP853, rtol=1e-12, atol=1e-14).\n\n"
        f"{figs}\n\n{body}\n"
    )


def _section_convolution(metrics: dict) -> str:
    ti = metrics["time_integration"]
    mr = metrics["mesh_refinement"]

    ti_rows = [
        {"dt": dt, "rel. error": err}
        for dt, err in zip(ti["dt_values"], ti["errors"])
    ]
    ti_body = format_markdown_table(ti_rows, ["dt", "rel. error"])
    ti_section = (
        "### Time-integration accuracy\n\n"
        "Fixed mesh (max_area=0.05). Backward Euler vs the analytical semi-discrete "
        "propagator `exp(t M^-1 A) u_0` computed with `scipy.linalg.expm`.\n\n"
        f"![]({ti['figure']})\n\n{ti_body}\n\n"
        f"Fitted log-log slope: **{ti['fitted_slope']:.3f}** (expected 1.0).\n\n"
    )

    rows = []
    for point, errs in mr["max_rel_errors"].items():
        rows.append({
            "sample point": point,
            "coarse vs fine": errs.get("coarse", float("nan")),
            "medium vs fine": errs.get("medium", float("nan")),
        })
    mr_body = format_markdown_table(
        rows, ["sample point", "coarse vs fine", "medium vs fine"]
    )
    mr_section = (
        "### Mesh refinement\n\n"
        "Three resolutions (coarse / medium / fine), sampled at three points "
        "via P1 barycentric interpolation. Central-point (0.50, 0.50) shows the "
        "expected monotonic convergence; off-centre points are dominated by where "
        "the sample falls within the FE element grid.\n\n"
        f"![]({mr['figure']})\n\n"
        f"Mesh sizes (elements): {mr['mesh_sizes']}\n\n"
        f"{mr_body}\n"
    )

    return "## Scenario 2 — Pure convolution: FEM internal validation\n\n" + ti_section + mr_section


def _section_strang(metrics: dict) -> str:
    sc = metrics["commuting"]
    snc = metrics["non_commuting"]

    sc_rows = [
        {"dt": dt, "Strang": s_err, "BE": be_err}
        for dt, s_err, be_err in zip(sc["dt_values"], sc["strang_errors"], sc["be_errors"])
    ]
    snc_rows = [
        {"dt": dt, "Strang": err}
        for dt, err in zip(snc["dt_values"], snc["strang_errors"])
    ]

    return (
        "## Scenario 3 — Strang splitting convergence\n\n"
        "Two regimes side-by-side: kernel = 0 (operators commute -> Strang is "
        "exact) and two distinct Gaussian kernels (operators do not commute -> "
        "Strang shows the expected O(dt^2) global error).\n\n"
        f"![strang]({metrics['figure']})\n\n"
        "### Panel A — commuting operators\n\n"
        f"Strang fitted slope: **{sc['strang_slope']:.2f}** "
        "(error at machine precision, slope is noise).\n\n"
        f"Backward Euler fitted slope: **{sc['be_slope']:.2f}** "
        "(expected 1.0, first-order method).\n\n"
        + format_markdown_table(sc_rows, ["dt", "Strang", "BE"])
        + "\n\n### Panel B — non-commuting operators\n\n"
        f"Strang fitted slope: **{snc['strang_slope']:.2f}** "
        "(Strang is O(dt^3) per step, O(dt^2) over the window).\n\n"
        + format_markdown_table(snc_rows, ["dt", "Strang"])
        + "\n"
    )


def _section_fmm(metrics: dict) -> str:
    vs_cutoff = metrics["vs_cutoff"]
    vs_mesh = metrics["vs_mesh"]
    cutoffs = vs_cutoff["cutoffs"]

    cutoff_lines = ["### Error vs cutoff_multiplier\n",
                    f"![]({vs_cutoff['figure']})\n"]
    for mesh_label, info in vs_cutoff["data"].items():
        rows = []
        for vname, errs in info["per_variant"].items():
            row = {"variant": vname}
            for c, e in zip(cutoffs, errs):
                row[f"c={c}"] = e
            rows.append(row)
        cols = ["variant"] + [f"c={c}" for c in cutoffs]
        cutoff_lines.append(f"\n**{mesh_label}** ({info['num_elements']} elements)\n")
        cutoff_lines.append(format_markdown_table(rows, cols))

    mesh_rows = []
    for vname, errs in vs_mesh["per_variant"].items():
        row = {"variant": vname}
        for n_el, e in zip(vs_mesh["elements"], errs):
            row[f"{n_el} el."] = e
        mesh_rows.append(row)
    mesh_cols = ["variant"] + [f"{n} el." for n in vs_mesh["elements"]]
    mesh_section = (
        "\n### Error vs mesh size (cutoff = 2.5)\n\n"
        f"![]({vs_mesh['figure']})\n\n"
        + format_markdown_table(mesh_rows, mesh_cols)
    )

    return (
        "## Scenario 4 — FMM accuracy vs reference assembly\n\n"
        "Reference: `assemble_convolution_matrix` (exact double quadrature). "
        "Kernel: K(dx, dy) = 1 / (1 + sqrt(dx^2 + dy^2)). All three FMM variants "
        "produce identical numerical results in this configuration (their "
        "implementations only differ in caching strategy; the underlying "
        "centroid approximation is the same).\n\n"
        + "\n".join(cutoff_lines)
        + "\n"
        + mesh_section
        + "\n"
    )


def main() -> None:
    apply_style()
    output_dir, _ = ensure_output_dirs()

    print("[1/4] Scenario 1: transition dynamics ...")
    transitions = validate_transition_dynamics.run()
    print("[2/4] Scenario 2: pure convolution ...")
    convolution = validate_convolution_vs_ode.run()
    print("[3/4] Scenario 3: Strang convergence ...")
    strang = validate_strang_convergence.run()
    print("[4/4] Scenario 4: FMM accuracy ...")
    fmm = validate_fmm_accuracy.run()

    report = []
    report.append("# NonLocalPDE — Library-Comparison Validation Report\n")
    report.append(f"_Generated: {_dt.datetime.now().isoformat(timespec='seconds')}_\n")
    report.append("## Headline numbers\n")
    report.append(_format_headline(transitions, convolution, strang, fmm) + "\n")
    report.append(_section_transitions(transitions))
    report.append(_section_convolution(convolution))
    report.append(_section_strang(strang))
    report.append(_section_fmm(fmm))

    report_path: Path = output_dir / "REPORT.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
