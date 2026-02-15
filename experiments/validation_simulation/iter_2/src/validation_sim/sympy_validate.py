from __future__ import annotations

from pathlib import Path

import sympy as sp


def validate_sympy(output_path: Path) -> None:
    t = sp.symbols("t", nonnegative=True)
    beta, gamma = sp.symbols("beta gamma", real=True)
    h0 = sp.Function("h0")
    m = sp.Function("m")
    x = sp.symbols("x", real=True)

    h = h0(t) * sp.exp(-beta * m(t) + gamma * x)
    s = sp.exp(-sp.integrate(h, (t, 0, t)))
    ds_dt = sp.diff(s, t)
    identity_1 = sp.simplify(ds_dt + h * s)

    w = sp.Function("w")
    t_sym = sp.symbols("t_sym", real=True)
    ih = sp.Function("I")
    identity_2 = sp.Eq(sp.Function("E_H")(w(x) * ih(t_sym)), sp.Function("P_T")(t_sym))

    lines = [
        "# SymPy Validation Report",
        "",
        "## C1 Survival Identity",
        f"S'(t) + h(t) S(t) simplifies to: {sp.simplify(identity_1)}",
        "",
        "## C3 Standardization Identity",
        "Symbolic form asserted: E_H[w(X) I(T>t)] = P_T(T>t)",
        f"Representative identity: {identity_2}",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
