# Two Symmetry Crossovers, Prime-Tick Field Reversals, and Universal Second-Order Laws in the Wave Trace of Signed Metric Lifts

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem, Jerusalem, Israel; work done while in research partnership with Axia, BRAG Research Partnership)

**Preprint DOI:** [10.5281/zenodo.25645165](https://doi.org/10.5281/zenodo.25645165)

## Overview

This repository contains the LaTeX source, compiled PDF, six publication-grade vector figures, live-verified bibliography metadata, and self-contained verification script for *Two Symmetry Crossovers, Prime-Tick Field Reversals, and Universal Second-Order Laws in the Wave Trace of Signed Metric Lifts*.

We establish rigorous finite-size laws for the connected spectral form factor $K_n$ and squared parametric current response $J_n$ of signed random $N$-sheet lifts of fixed regular reflectionless metric graphs under both magnetic flux (orthogonal to unitary) and $\mathrm{SU}(2)$ spin-orbit (orthogonal to symplectic) tuning:

1. **Uniform early-time symmetry crossovers (Theorem 1, Corollaries 1–2, Proposition 1):** Uniform $O(T^3/N + e^{-cT})$ convergence to explicit cycle limits across $\gamma \ge 0$, calibrated crossover half-width $\log 2 / n$ and parameter-free sum rules on mixing integer clocks, extension to incommensurate metric clocks, and Wronskian spectral sensitivities, spacing-ratio stability, and uniform attenuation budgets.
2. **Six-port realization, exact short-time laws, and first inverse-sheet coefficient (Propositions 2–3, Theorem 2):** Exact two-tick variances, Schur-complement avoided-crossing certificates for the compressed half-period operator $H = V^\dagger R V$, and exact decomposition of $B_n^Y$ across all five excess-one topologies.
3. **Prime-tick spin field reversals and critical sheet scale (Theorems 3–5, Corollary 3):** Asymptotic count $E_p = c_{\mathrm{lin}} p + c_{\mathrm{log}}\log p + O(1)$ of prime-tick spin extrema certified across all 44 primes $5 \le p \le 199$, exact long-loop stationary cancellation and Pfaffian-quartic strong-field slope of $B_n(u)$, and the three-regime phase diagram at $h_n = nN/5^n$ with exact transition window $h \in (1/8, \frac{1}{12}\sqrt{21/5})$.
4. **Double-lap centering cancellation, universal second-order profiles, and hardware protocols (Theorems 6–8, Corollary 4, Proposition 4):** Non-negative exact double-lap cancellation across all regular integer clocks, universal clock-normalized second-order profiles $C_Y(n\gamma)$ across both parities with a unique simple spin crossing at $e^{x_*} + 3x_* = 9$ ($x_* = 1.5024456397\ldots$), an exact rational 11-tick open-junction protocol ($+0.00761738299$), and a 9-tick closed-network coherent block-projection probe.

## Repository Contents

- `tex/main.tex` — Complete self-contained LaTeX manuscript (8 Theorems, 5 Corollaries, 4 Propositions, linked Table of Notation).
- [`tex/main.pdf`](tex/main.pdf) — Compiled manuscript.
- `tex/figures/*.pdf` — Six vector PDF figures regenerated from `code/verify_and_plot.py`.
- `code/verify_and_plot.py` — Independent `python-flint` ARB, exact integer Bernstein, exact rational, and Monte Carlo verification and figure-generation script.
- `data/verification_summary.json` — Machine-readable summary of all certified checks.
- `data/verified_refs.json` — Live-verified arXiv and primary-source reference metadata.

## Reproducibility

```bash
python code/verify_and_plot.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

Requires Python 3 with `numpy`, `matplotlib`, and `python-flint`.

## Math Brain Program

This work was carried out within the Math Brain program ([math-brain-public](https://github.com/yspennstate/math-brain-public)) and the Brain framework ([brain-framework-public](https://github.com/yspennstate/brain-framework-public)).
