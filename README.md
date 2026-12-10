# Tri-Geometry Calogero–Sutherland Matrix Riccati Laws, Compact Unitary Isoperimetry, and Bézoutian–Schur–Hadamard Reductions for Finite Free Information Inequalities

Companion formalization and exact rational verification artifact for Eriksson Lab Cycle 38 (addressing Conjectures 1.10 and 1.11 of Unitary Finite Free Information Theory).

## Contents
- `lean/FfitRiccati.lean` & `lean/AuditAxioms.lean`: Standalone `Init`-only Lean 4.36.0 formalization (18 theorems, `-DwarningAsError=true`, `0 sorry`, `0 Classical.choice`, `0 Lean.ofReduceBool`).
- `scripts/verify_zero_float.py`: AST-pure zero-float exact-$\mathbb{Q}/\mathbb{Q}[i]$ verifier certifying all core algebraic identities and exact rational counterexamples.
- `scripts/make_figures.py`: Reproducible STIX vector PDF figure generator (`paper/figs/`).
- `paper/paper.tex` & `paper/paper.pdf`: Camera-ready A4 manuscript (0 LaTeX warnings, 0 overfull boxes).

## Reproducing All Checks
```bash
# 1. AST-pure zero-float exact-Q / Q[i] verification
python3 scripts/verify_zero_float.py

# 2. Standalone Init-only Lean 4.36.0 build + axiom audit
cd lean
lean -DwarningAsError=true -o FfitRiccati.olean FfitRiccati.lean
LEAN_PATH=. lean -DwarningAsError=true AuditAxioms.lean
```
