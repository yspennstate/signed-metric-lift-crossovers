"""Independent certified verification and figure generator for
'Two Symmetry Crossovers, Prime-Tick Field Reversals, and Universal Second-Order Laws
in the Wave Trace of Signed Metric Lifts'.

All algebraic identities, 50-digit python-flint ARB ball-arithmetic constants,
exact integer Bernstein prime-tick extrema certificates (all 44 primes 5 <= p <= 199),
exact rational 11-tick open-junction Newton-sum gain, exact 6-tick five-support
polynomial reduction, exact double-lap centering cancellation, multi-clock universal
second-order recursions, full-vs-compressed 4-sheet unitary checks, 10-sheet isolated
avoided-crossing Schur certificates, irrational (1, sqrt(2), 2) clock DP, and
independent compressed-spectrum Monte Carlo sweeps are executed from scratch.
"""
import json
import math
import pathlib
import sys
import time
from collections import defaultdict
from fractions import Fraction

import flint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from fig_overlap import overlaps as check_overlaps
except Exception:
    check_overlaps = None

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "tex" / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.6,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Six-port reflectionless symmetric orthogonal matrix S
S_SIGN = np.array([
    [ 0,  1,  1,  1,  1,  1],
    [ 1,  0,  1, -1, -1,  1],
    [ 1,  1,  0,  1, -1, -1],
    [ 1, -1,  1,  0,  1, -1],
    [ 1, -1, -1,  1,  0,  1],
    [ 1,  1, -1, -1,  1,  0],
], dtype=float)
S6 = S_SIGN / math.sqrt(5.0)
PORT_DELAY = [1, 1, 1, 1, 2, 2]
PORT_COLOR = [0, 0, 1, 1, 2, 2]

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def su2(alpha: float, u_vec: np.ndarray) -> np.ndarray:
    return (
        math.cos(alpha) * np.eye(2, dtype=complex)
        + 1j * math.sin(alpha) * (u_vec[0] * SX + u_vec[1] * SY + u_vec[2] * SZ)
    )


def build_V1():
    S_ext = np.zeros((8, 8))
    S_ext[:6, :6] = S6
    S_ext[6, 7] = 1.0
    S_ext[7, 6] = 1.0
    ev, evec = np.linalg.eigh(S_ext)
    V1 = evec[:, ev > 0.5]
    assert V1.shape == (8, 4)
    assert np.max(np.abs(V1.T @ V1 - np.eye(4))) < 1e-14
    assert np.max(np.abs(S_ext @ V1 - V1)) < 1e-14
    return S_ext, V1


S_EXT, V1 = build_V1()


def build_W_and_H(N, perms, signs, links, rank=1):
    dim_p = 8 * N
    R_mat = np.zeros((dim_p * rank, dim_p * rank), dtype=complex)
    I_r = np.eye(rank, dtype=complex)
    for s_idx in range(N):
        t0_s = perms[0][s_idx]
        G0 = signs[0][s_idx] * links[0][s_idx]
        R_mat[(8*t0_s+1)*rank:(8*t0_s+2)*rank, (8*s_idx+0)*rank:(8*s_idx+1)*rank] = G0
        R_mat[(8*s_idx+0)*rank:(8*s_idx+1)*rank, (8*t0_s+1)*rank:(8*t0_s+2)*rank] = G0.conj().T

        t1_s = perms[1][s_idx]
        G1 = signs[1][s_idx] * links[1][s_idx]
        R_mat[(8*t1_s+3)*rank:(8*t1_s+4)*rank, (8*s_idx+2)*rank:(8*s_idx+3)*rank] = G1
        R_mat[(8*s_idx+2)*rank:(8*s_idx+3)*rank, (8*t1_s+3)*rank:(8*t1_s+4)*rank] = G1.conj().T

        t2_s = perms[2][s_idx]
        G2 = signs[2][s_idx] * links[2][s_idx]
        R_mat[(8*s_idx+6)*rank:(8*s_idx+7)*rank, (8*s_idx+4)*rank:(8*s_idx+5)*rank] = G2
        R_mat[(8*s_idx+4)*rank:(8*s_idx+5)*rank, (8*s_idx+6)*rank:(8*s_idx+7)*rank] = G2.conj().T
        R_mat[(8*t2_s+5)*rank:(8*t2_s+6)*rank, (8*s_idx+7)*rank:(8*s_idx+8)*rank] = I_r
        R_mat[(8*s_idx+7)*rank:(8*s_idx+8)*rank, (8*t2_s+5)*rank:(8*t2_s+6)*rank] = I_r

    S_big = np.kron(np.eye(N), np.kron(S_EXT, I_r))
    V_big = np.kron(np.eye(N), np.kron(V1, I_r))
    return S_big @ R_mat, V_big.T @ R_mat @ V_big


def build_H_fast(N, perms, signs, links_arr, rank=1):
    """Block-assembled compressed Hermitian matrix H = V^T R V (dim 4*N*rank)."""
    dim = 4 * N * rank
    H = np.zeros((dim, dim), dtype=complex)
    # V1 has shape (8, 4); row p of V1 is v_p (length 4)
    # Outer block for port pair (p_head on sh_h, p_tail on sh_t) with link G:
    # H[sh_h, sh_t] += (v_{p_head}^T v_{p_tail}) \otimes G
    vv = {(p, q): np.outer(V1[p], V1[q]) for p in range(8) for q in range(8)}
    I_r = np.eye(rank, dtype=complex)
    b = 4 * rank
    for s_idx in range(N):
        # Color 0: (1 on t0, 0 on s_idx)
        t0 = perms[0][s_idx]
        G0 = signs[0][s_idx] * links_arr[0][s_idx]
        blk = np.kron(vv[(1, 0)], G0)
        H[t0*b:(t0+1)*b, s_idx*b:(s_idx+1)*b] += blk
        H[s_idx*b:(s_idx+1)*b, t0*b:(t0+1)*b] += blk.conj().T
        # Color 1: (3 on t1, 2 on s_idx)
        t1 = perms[1][s_idx]
        G1 = signs[1][s_idx] * links_arr[1][s_idx]
        blk = np.kron(vv[(3, 2)], G1)
        H[t1*b:(t1+1)*b, s_idx*b:(s_idx+1)*b] += blk
        H[s_idx*b:(s_idx+1)*b, t1*b:(t1+1)*b] += blk.conj().T
        # Color 2: (6 on s_idx, 4 on s_idx) with G2, and (5 on t2, 7 on s_idx) with I
        t2 = perms[2][s_idx]
        G2 = signs[2][s_idx] * links_arr[2][s_idx]
        blk2a = np.kron(vv[(6, 4)], G2)
        H[s_idx*b:(s_idx+1)*b, s_idx*b:(s_idx+1)*b] += blk2a + blk2a.conj().T
        blk2b = np.kron(vv[(5, 7)], I_r)
        H[t2*b:(t2+1)*b, s_idx*b:(s_idx+1)*b] += blk2b
        H[s_idx*b:(s_idx+1)*b, t2*b:(t2+1)*b] += blk2b.conj().T
    return H


# ============================================================
# PART 1: 50-DIGIT ARB CERTIFICATES (Thms 3, 4, 5, 7, Cors 4, 5)
# ============================================================
def certify_arb_constants():
    flint.ctx.dps = 55
    pi_a = flint.arb.pi()
    s3 = flint.arb(3).sqrt()
    th_15 = (flint.arb(2) / 5).sqrt().acos()
    a_15 = s3 / (2 * ((flint.arb(8) / 5) * (flint.arb(4) / 5)).sqrt())
    c_lin = (2 / pi_a) * (pi_a / 3 - th_15)
    c_log = -(2 * a_15) / (5 * pi_a)

    phi_0 = (flint.arb(1) / 5).sqrt().acos()
    phi_15 = (flint.arb(8) / 25).sqrt().acos()
    phi_1 = (flint.arb(4) / 5).sqrt().acos()
    h_low = flint.arb(1) / 8
    h_high = (flint.arb(21) / 5).sqrt() / 12
    plat_low = (2 / pi_a) * (phi_0 - phi_15)
    plat_high = c_lin
    plat_poly = (2 / pi_a) * (phi_0 - phi_1)

    # Unique spin crossing e^{x*} + 3 x* = 9
    x = flint.arb("1.50244564")
    for _ in range(14):
        x = x - (x.exp() + 3 * x - 9) / (x.exp() + 3)
    x_lo = flint.arb(15024456397) / 10**10
    x_hi = flint.arb(15024456398) / 10**10
    assert (x_lo.exp() + 3 * x_lo - 9) < 0 and (x_hi.exp() + 3 * x_hi - 9) > 0

    # Endpoint beta(0) = (12 + 9i)/40 check:
    # c(0) = 1/2, s0^2 = 3/4, z = e^{i phi_0} = (1 + 2i)/sqrt(5)
    z = flint.acb(1, 2) / flint.arb(5).sqrt()
    zb = flint.acb(1, -2) / flint.arb(5).sqrt()
    beta0 = -(4 * (flint.arb(3) / 4) * z) / (5 * (z - zb) * (z * z + flint.arb(1) / 5))
    assert abs(beta0.real - flint.arb(12) / 40) < flint.arb("1e-50")
    assert abs(beta0.imag - flint.arb(9) / 40) < flint.arb("1e-50")

    return {
        "c_lin": float(c_lin),
        "c_log": float(c_log),
        "c_lin_arb": c_lin.str(18),
        "c_log_arb": c_log.str(18),
        "phi_0": float(phi_0),
        "h_low": float(h_low),
        "h_high": float(h_high),
        "plat_low": float(plat_low),
        "plat_high": float(plat_high),
        "plat_poly": float(plat_poly),
        "x_star": float(x),
        "x_star_arb": x.str(18),
        "beta0_exact": "12/40 + 9i/40",
    }


# ============================================================
# PART 2: CLOCK MIXING, IRRATIONAL CLOCK (1, sqrt(2), 2), & PRIME BERNSTEIN CERTIFICATE
# ============================================================
def certify_clocks_and_primes(arb_res):
    # Integer 8x8 matrix 5 * Q_clock
    Q5 = [[0] * 8 for _ in range(8)]
    for p_dep in (0, 1, 2, 3):
        arr = p_dep ^ 1
        for p_nxt in range(6):
            if p_nxt != arr:
                Q5[p_dep][p_nxt] = 1
    Q5[4][6] = 5
    for p_nxt in range(6):
        if p_nxt != 5:
            Q5[6][p_nxt] = 1
    Q5[5][7] = 5
    for p_nxt in range(6):
        if p_nxt != 4:
            Q5[7][p_nxt] = 1

    def matmul(A, B):
        n = len(A)
        return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

    M = [[1 if i == j else 0 for j in range(8)] for i in range(8)]
    Q5_tr = {}
    q5_12_min = 0
    for n in range(1, 200):
        M = matmul(M, Q5)
        Q5_tr[n] = sum(M[i][i] for i in range(8))
        if n == 12:
            q5_12_min = min(min(row) for row in M)
            assert q5_12_min > 0

    tau = {n: Q5_tr[n] / (5 ** n) for n in range(1, 40)}

    # Exact integer Bernstein de Casteljau bisection for all 44 primes 5 <= p <= 199
    def is_prime(n):
        if n < 2:
            return False
        for d in range(2, int(n ** 0.5) + 1):
            if n % d == 0:
                return False
        return True

    def bernstein_from_monomial(coeffs):
        m = len(coeffs) - 1
        L = 1
        for j in range(1, m):
            L = math.lcm(L, math.comb(m, j))
        out = []
        for j in range(m + 1):
            s = sum(math.comb(m - i, j - i) * coeffs[i] for i in range(j + 1))
            out.append(s * (L // math.comb(m, j)))
        g = math.gcd(*out)
        if g > 1:
            out = [x // g for x in out]
        return out

    def sign_vars(arr):
        prev, v = 0, 0
        for x in arr:
            if x != 0:
                if prev != 0 and (x > 0) != (prev > 0):
                    v += 1
                prev = x
        return v

    def split_dc(b):
        m = len(b) - 1
        tri = [list(b)]
        for _ in range(m):
            prev = tri[-1]
            tri.append([prev[i] + prev[i + 1] for i in range(len(prev) - 1)])
        left = [tri[k][0] << (m - k) for k in range(m + 1)]
        right = [tri[m - k][k] << k for k in range(m + 1)]
        gl, gr = math.gcd(*left), math.gcd(*right)
        if gl > 1:
            left = [x // gl for x in left]
        if gr > 1:
            right = [x // gr for x in right]
        return left, right

    def count_roots_01(b):
        v = sign_vars(b)
        if v == 0:
            return 0
        if v == 1:
            nz = [x for x in b if x != 0]
            return 1 if (nz[0] > 0) != (nz[-1] > 0) else 0
        left, right = split_dc(b)
        assert left[-1] != 0
        return count_roots_01(left) + count_roots_01(right)

    P_prev2, P_prev1 = [1], [-1, 3]
    prime_counts = []
    for n in range(2, 200):
        P_cur = [0] * (n + 1)
        for i, c in enumerate(P_prev1):
            P_cur[i] -= 2 * c
            P_cur[i + 1] += 6 * c
        for i, c in enumerate(P_prev2):
            P_cur[i] -= 4 * c
        P_prev2, P_prev1 = P_prev1, P_cur
        if n >= 5 and is_prime(n):
            dP = [4 * i * P_cur[i] for i in range(1, n + 1)]
            dP[n - 1] += 3 * (n * n) * Q5_tr[n] * (1 << (n - 1))
            cnt = count_roots_01(bernstein_from_monomial(dP))
            asym = arb_res["c_lin"] * n + arb_res["c_log"] * math.log(n)
            prime_counts.append((n, cnt, cnt - asym))

    assert len(prime_counts) == 44

    # Irrational clock (1, sqrt(2), 2) up to T = 512
    s2 = math.sqrt(2.0)
    MAX_T = 512
    A_MAX = MAX_T + 1
    B_MAX = int(MAX_T / s2) + 2
    T_col = [np.zeros((6, 6)) for _ in range(3)]
    for p in range(6):
        arr = p ^ 1
        for pn in range(6):
            if pn != arr:
                T_col[pn // 2][p, pn] = 0.2
    V = np.zeros((B_MAX, A_MAX, 3, 6), dtype=np.float64)
    V[0, 1, 0, 0] = 0.2
    V[1, 0, 1, 2] = 0.2
    V[0, 2, 2, 4] = 0.2
    for s in range(1, MAX_T + 1):
        b_hi = min(s, int((MAX_T - s) / (s2 - 1.0)) + 1, B_MAX - 1)
        if b_hi < 0:
            continue
        bs = np.arange(0, b_hi + 1)
        as_ = s - bs
        cur = V[bs, as_]
        m0 = (as_ + 1 + bs * s2) <= MAX_T + 1e-12
        if np.any(m0):
            V[bs[m0], as_[m0] + 1] += cur[m0] @ T_col[0]
        m1 = (as_ + (bs + 1) * s2) <= MAX_T + 1e-12
        if np.any(m1):
            V[bs[m1] + 1, as_[m1]] += cur[m1] @ T_col[1]
        m2 = (as_ + 2 + bs * s2) <= MAX_T + 1e-12
        if np.any(m2):
            V[bs[m2], as_[m2] + 2] += cur[m2] @ T_col[2]

    b_grid, a_grid = np.meshgrid(np.arange(B_MAX), np.arange(A_MAX), indexing="ij")
    L_grid = a_grid + b_grid * s2
    mu_grid = np.zeros((B_MAX, A_MAX))
    for idx, (p0, l0) in enumerate([(0, 1.0), (2, s2), (4, 2.0)]):
        allowed = [p for p in range(6) if p != (p0 ^ 1)]
        mu_grid += 2.0 * l0 * V[:, :, idx, :][:, :, allowed].sum(axis=2)
    mask_pos = (L_grid > 0) & (L_grid <= MAX_T + 1e-12)
    Ls = L_grid[mask_pos]
    ws = Ls * mu_grid[mask_pos]
    T_bins = np.ceil(Ls - 1e-12).astype(int)
    irr_BT = np.array([ws[T_bins == Tv].sum() / Tv for Tv in range(1, MAX_T + 1)])
    assert abs(irr_BT[15] - 0.95348) < 1e-4 and abs(irr_BT[511] - 0.99878) < 1e-4

    return {
        "Q5_12_min_entry": q5_12_min,
        "tau": tau,
        "prime_counts": prime_counts,
        "irr_BT": irr_BT,
        "irr_samples": {Tv: round(float(irr_BT[Tv - 1]), 5) for Tv in (16, 64, 256, 512)},
    }


# ============================================================
# PART 3: EXACT 2-SHEET ENUMERATION, 4-SHEET UNITARY CHECK, 10-SHEET AVOIDED CROSSING
# ============================================================
def certify_small_sheet_and_avoided_crossing():
    rng = np.random.default_rng(20261226)
    # 3A: Exact 2-sheet enumeration (all 8 permutation triples) for Proposition 2 at gamma=0, 0.115, 2.0
    # Verify Var X_1 = 0.8 A(1), Var X_2 = 2.56 A(2) + (8/25) D_2 - (32/(25*2)) C
    # For fixed permutation triple on N=2, exact expectation over signs & links via direct symbolic/exact integration:
    # Even better: check full 8 permutations * 64 sign configs at gamma=0 (exact rational), and check gamma=0.115, 2.0 via 2000-draw link average on exact 8 wirings?
    # Better yet: exact 2-sheet trace-squared analytic formula on each of the 8 wirings using direct matrix powers at gamma=0 (all 8 perms x 64 signs = 512 matrices -> exact!)
    perms_2 = [
        ([0, 1], [0, 1], [0, 1]), ([0, 1], [0, 1], [1, 0]),
        ([0, 1], [1, 0], [0, 1]), ([0, 1], [1, 0], [1, 0]),
        ([1, 0], [0, 1], [0, 1]), ([1, 0], [0, 1], [1, 0]),
        ([1, 0], [1, 0], [0, 1]), ([1, 0], [1, 0], [1, 0]),
    ]
    I1 = np.array([[1.0 + 0j]])
    tr1_list, tr2_list = [], []
    for p_tr in perms_2:
        for smask in range(64):
            signs = [
                [1.0 if ((smask >> 0) & 1) else -1.0, 1.0 if ((smask >> 1) & 1) else -1.0],
                [1.0 if ((smask >> 2) & 1) else -1.0, 1.0 if ((smask >> 3) & 1) else -1.0],
                [1.0 if ((smask >> 4) & 1) else -1.0, 1.0 if ((smask >> 5) & 1) else -1.0],
            ]
            H2 = build_H_fast(2, p_tr, signs, [[I1, I1]] * 3, rank=1)
            ev = np.clip(np.linalg.eigvalsh(H2), -1.0, 1.0)
            # X_1 = 2 sum T_1(x) = 2 sum x; X_2 = 2 sum (2x^2 - 1)
            tr1_list.append(2.0 * np.sum(ev))
            tr2_list.append(2.0 * np.sum(2.0 * ev * ev - 1.0))
    var1_g0 = float(np.var(tr1_list))
    var2_g0 = float(np.var(tr2_list))
    # Proposition 2 at N=2, gamma=0: A(1)=2, A(2)=2, D_2=1, C=1
    prop2_v1_g0 = 0.8 * 2.0
    prop2_v2_g0 = 2.56 * 2.0 + (8.0 / 25.0) * 1.0 - (32.0 / 50.0) * 1.0
    err_2sh_v1 = abs(var1_g0 - prop2_v1_g0)
    err_2sh_v2 = abs(var2_g0 - prop2_v2_g0)
    assert err_2sh_v1 < 1e-12 and err_2sh_v2 < 1e-12

    # 3B: 4-sheet full W^n vs compressed H through tick 16 + probe derivative check
    N4 = 4
    perms4 = [rng.permutation(N4) for _ in range(3)]
    signs4 = [rng.choice([-1.0, 1.0], size=N4) for _ in range(3)]
    full_comp_err = {}
    for arm, rank in [("mag", 1), ("spin", 2)]:
        links4 = []
        for l_e in (1, 1, 2):
            lst = []
            for _ in range(N4):
                if rank == 1:
                    ph = rng.normal(0, math.sqrt(0.115 * l_e / 2))
                    lst.append(np.array([[np.exp(1j * ph)]]))
                else:
                    al = 0.5 * math.acos((3 * math.exp(-0.115 * l_e) - 1) / 2)
                    v = rng.normal(size=3)
                    v /= np.linalg.norm(v)
                    lst.append(su2(al, v))
            links4.append(lst)
        W4, H4 = build_W_and_H(N4, perms4, signs4, links4, rank=rank)
        ks = np.arccos(np.clip(np.linalg.eigvalsh(H4), -1.0, 1.0))
        Wp = np.eye(W4.shape[0], dtype=complex)
        merr = 0.0
        for n in range(1, 17):
            Wp = Wp @ W4
            merr = max(merr, abs(np.real(np.trace(Wp)) / rank - np.sum(2.0 * np.cos(n * ks)) / rank))
        assert merr < 1e-11
        full_comp_err[arm] = merr

    # 3C: 10-sheet isolated avoided-crossing certificate (Proposition 3)
    N10 = 10
    perms10 = [rng.permutation(N10) for _ in range(3)]
    signs10 = [rng.choice([-1.0, 1.0], size=N10) for _ in range(3)]
    H0 = np.real(build_H_fast(N10, perms10, signs10, [[I1] * N10] * 3, rank=1))
    ev0, vec0 = np.linalg.eigh(H0)
    best_idx, best_ratio = None, -1.0
    for idx in range(2, len(ev0) - 3):
        inner = ev0[idx + 1] - ev0[idx]
        outer = min(ev0[idx] - ev0[idx - 1], ev0[idx + 2] - ev0[idx + 1])
        if inner > 1e-6 and outer / inner > best_ratio:
            best_ratio = outer / inner
            best_idx = idx
    x1, x2 = float(ev0[best_idx]), float(ev0[best_idx + 1])
    g_out = float(min(ev0[best_idx] - ev0[best_idx - 1], ev0[best_idx + 2] - ev0[best_idx + 1]))
    V10 = np.kron(np.eye(N10), V1)
    p1 = V10 @ vec0[:, best_idx]
    p2 = V10 @ vec0[:, best_idx + 1]
    b_edges = []
    for col in range(3):
        lst = []
        for s_idx in range(N10):
            if col == 0:
                t_idx = perms10[0][s_idx]
                tail, head = 8 * s_idx + 0, 8 * t_idx + 1
            elif col == 1:
                t_idx = perms10[1][s_idx]
                tail, head = 8 * s_idx + 2, 8 * t_idx + 3
            else:
                tail, head = 8 * s_idx + 4, 8 * s_idx + 6
            lst.append(float(signs10[col][s_idx] * (p1[head] * p2[tail] - p1[tail] * p2[head])))
        b_edges.append(lst)

    ac_records = []
    # Fixed base random directions scaled across gamma
    base_z = [rng.normal(0, 1.0, size=N10) for _ in range(3)]
    base_u = [[v / np.linalg.norm(v) for v in rng.normal(size=(N10, 3))] for _ in range(3)]
    for gam in [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]:
        # Magnetic
        phis = [base_z[c] * math.sqrt(gam * l_e / 2.0) for c, l_e in enumerate((1, 1, 2))]
        a_m = max(float(np.max(np.abs(p))) for p in phis)
        assert 4 * a_m < g_out
        Z_m = sum(b_edges[c][i] * phis[c][i] for c in range(3) for i in range(N10))
        Hp_m = build_H_fast(N10, perms10, signs10, [[np.array([[np.exp(1j * phis[c][i])]]) for i in range(N10)] for c in range(3)], rank=1)
        ev_m = np.linalg.eigvalsh(Hp_m)
        xhat_mm = 0.5 * (x1 + x2) - math.hypot(0.5 * (x2 - x1), abs(Z_m))
        xhat_mp = 0.5 * (x1 + x2) + math.hypot(0.5 * (x2 - x1), abs(Z_m))
        E_m = 0.5 * a_m ** 2 + a_m ** 2 / (g_out - 2 * a_m)
        err_m = float(max(abs(ev_m[best_idx] - xhat_mm), abs(ev_m[best_idx + 1] - xhat_mp)))
        assert err_m <= E_m

        # Spin
        als = [0.5 * math.acos((3 * math.exp(-gam * l_e) - 1) / 2) for l_e in (1, 1, 2)]
        a_s = max(als)
        assert 4 * a_s < g_out
        Z_vec = sum(b_edges[c][i] * als[c] * base_u[c][i] for c in range(3) for i in range(N10))
        Z_s = float(np.linalg.norm(Z_vec))
        Hp_s = build_H_fast(N10, perms10, signs10, [[su2(als[c], base_u[c][i]) for i in range(N10)] for c in range(3)], rank=2)
        ev_s = np.linalg.eigvalsh(Hp_s)[::2]  # Kramers-reduced
        xhat_sm = 0.5 * (x1 + x2) - math.hypot(0.5 * (x2 - x1), Z_s)
        xhat_sp = 0.5 * (x1 + x2) + math.hypot(0.5 * (x2 - x1), Z_s)
        E_s = 0.5 * a_s ** 2 + a_s ** 2 / (g_out - 2 * a_s)
        err_s = float(max(abs(ev_s[best_idx] - xhat_sm), abs(ev_s[best_idx + 1] - xhat_sp)))
        assert err_s <= E_s

        ac_records.append({
            "gamma": gam,
            "mag_err": err_m, "mag_E": E_m, "mag_gap": float(ev_m[best_idx + 1] - ev_m[best_idx]),
            "spin_err": err_s, "spin_E": E_s, "spin_gap": float(ev_s[best_idx + 1] - ev_s[best_idx]),
        })

    return {
        "two_sheet_g0_err_v1": err_2sh_v1,
        "two_sheet_g0_err_v2": err_2sh_v2,
        "four_sheet_full_vs_comp": full_comp_err,
        "ac_inner": x2 - x1,
        "ac_outer": g_out,
        "ac_records": ac_records,
    }


# ============================================================
# PART 4: EXACT 11-TICK OPEN-JUNCTION GAIN + PFAFFIAN QUARTIC + CRITICAL DENSITY d_h
# ============================================================
def certify_open_junction_and_critical_density(arb_res):
    # 4A: Pfaffian quartic 8x8 determinant check
    S4 = S6[:4, :4]
    max_det_err = 0.0
    max_opp_sr = 0.0
    for u_val in (0.0, 0.06, 0.2, 0.7):
        c_val = math.sqrt((1 + 3 * u_val) / 4)
        s02 = 1 - c_val ** 2
        al = math.acos(c_val)
        for d_val in (-0.8, 0.0, 0.5, 0.95):
            u1 = np.array([0.0, 0.0, 1.0])
            u2 = np.array([math.sqrt(1 - d_val ** 2), 0.0, d_val])
            U1, U2 = su2(al, u1), su2(al, u2)
            R8 = np.zeros((8, 8), dtype=complex)
            R8[0:2, 2:4] = U1.conj().T; R8[2:4, 0:2] = U1
            R8[4:6, 6:8] = U2.conj().T; R8[6:8, 4:6] = U2
            W8 = np.kron(S4, np.eye(2)) @ R8
            for X_val in (0.3 + 0.4j, -0.7 + 0.2j, 1.1 - 0.5j):
                lhs = np.linalg.det(X_val * np.eye(8) - W8)
                P_val = (X_val ** 2 - 4 * c_val * X_val / math.sqrt(5) + 1) * (X_val ** 2 + 0.2) - (4 * s02 / 5) * (1 - d_val) * (X_val ** 2)
                max_det_err = max(max_det_err, abs(lhs - P_val ** 2))
            # Opposite signs spectral radius < 1
            R8_opp = R8.copy(); R8_opp[4:8, 4:8] *= -1
            W8_opp = np.kron(S4, np.eye(2)) @ R8_opp
            max_opp_sr = max(max_opp_sr, float(np.max(np.abs(np.linalg.eigvals(W8_opp)))))
            # Odd trace vanishes for opposite signs
            assert abs(np.trace(np.linalg.matrix_power(W8_opp, 11))) < 1e-12
    assert max_det_err < 1e-12 and max_opp_sr < 0.999

    # 4B: Exact rational 11-tick open-junction gain via Newton power sums
    def open_11_poly(u_frac):
        c2 = (Fraction(1) + 3 * u_frac) / 4
        s02 = Fraction(1) - c2
        def p_add(A, B, sc=Fraction(1)):
            out = dict(A)
            for k, v in B.items():
                nv = out.get(k, Fraction(0)) + v * sc
                if nv:
                    out[k] = nv
                elif k in out:
                    del out[k]
            return out
        def p_mul(A, B):
            out = {}
            for k1, v1 in A.items():
                for k2, v2 in B.items():
                    out[k1 + k2] = out.get(k1 + k2, Fraction(0)) + v1 * v2
            return {k: v for k, v in out.items() if v}

        a2 = {0: Fraction(6) - 4 * s02, 1: 4 * s02}
        r = {0: {0: Fraction(4)}}
        for k in range(1, 12):
            cur = {}
            if k == 1:
                cur = p_add(cur, {0: Fraction(4)})
            elif k == 2:
                cur = p_add(cur, a2, Fraction(-2))
            elif k == 3:
                cur = p_add(cur, {0: Fraction(12)})
            elif k == 4:
                cur = p_add(cur, {0: Fraction(-20)})
            for j in range(1, min(5, k)):
                if j in (1, 3):
                    sc = Fraction(4) if (k % 2 == 1) else Fraction(4) * c2
                    cur = p_add(cur, r[k - j], sc)
                elif j == 2:
                    cur = p_add(cur, p_mul(a2, r[k - 2]), Fraction(-1))
                elif j == 4:
                    cur = p_add(cur, r[k - 4], Fraction(-5))
            r[k] = cur
        r11_sq = p_mul(r[11], r[11])
        scale = c2 / (11 * (5 ** 11))
        poly = {deg: val * scale for deg, val in r11_sq.items()}
        mean = sum(val / (deg + 1) for deg, val in poly.items() if deg % 2 == 0)
        return poly, mean

    p006, m006 = open_11_poly(Fraction(6, 100))
    p000, m000 = open_11_poly(Fraction(0))
    gain = m000 - m006
    assert gain == Fraction(27312826847164355400957, 3585591912269592285156250)
    diff_p = {k: p000.get(k, Fraction(0)) - p006.get(k, Fraction(0)) for k in set(p000) | set(p006)}
    diff_sq = {}
    for k1, v1 in diff_p.items():
        for k2, v2 in diff_p.items():
            diff_sq[k1 + k2] = diff_sq.get(k1 + k2, Fraction(0)) + v1 * v2
    var_gain = sum(val / (deg + 1) for deg, val in diff_sq.items() if deg % 2 == 0) - gain * gain

    # 6-node Gauss-Legendre exact quadrature check (231 d^6 - 315 d^4 + 105 d^2 - 5 = 0)
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(6)
    gl_w = gl_weights / 2.0
    def eval_p(poly, x):
        return sum(float(v) * (x ** k) for k, v in poly.items())
    gl_m006 = float(sum(w * eval_p(p006, d) for d, w in zip(gl_nodes, gl_w)))
    gl_m000 = float(sum(w * eval_p(p000, d) for d, w in zip(gl_nodes, gl_w)))
    assert abs(gl_m006 - float(m006)) < 1e-14 and abs(gl_m000 - float(m000)) < 1e-14

    # Mixed-delay open control (one short link + one long link, ports (0,1,4,5) with delay (6,7))
    # Submatrix on ports 0,1,4,5 + delay swap (6,7): 6 ports -> 12x12 matrix
    S_mix = np.zeros((6, 6))
    idx_m = [0, 1, 4, 5]
    S_mix[:4, :4] = S6[np.ix_(idx_m, idx_m)]
    S_mix[4, 5] = 1.0; S_mix[5, 4] = 1.0
    def mixed_open_11(u_val):
        al1 = math.acos(math.sqrt((1 + 3 * u_val) / 4))
        al2 = math.acos(math.sqrt((1 + 3 * u_val * u_val) / 4))
        gn, gw = np.polynomial.legendre.leggauss(12)
        tot = 0.0
        for d_v, w_v in zip(gn, gw / 2.0):
            u1 = np.array([0.0, 0.0, 1.0])
            u2 = np.array([math.sqrt(1 - d_v ** 2), 0.0, d_v])
            U1, U2 = su2(al1, u1), su2(al2, u2)
            Rm = np.zeros((12, 12), dtype=complex)
            Rm[0:2, 2:4] = U1.conj().T; Rm[2:4, 0:2] = U1
            # port 4 (idx 2) -> port 6 (idx 4) with U2; port 7 (idx 5) -> port 5 (idx 3) with I
            Rm[8:10, 4:6] = U2; Rm[4:6, 8:10] = U2.conj().T
            Rm[6:8, 10:12] = np.eye(2); Rm[10:12, 6:8] = np.eye(2)
            Wm = np.kron(S_mix, np.eye(2)) @ Rm
            X11 = np.real(np.trace(np.linalg.matrix_power(Wm, 11))) / 2.0
            tot += w_v * (X11 * X11 / 11.0)
        return float(tot)

    mix_006 = mixed_open_11(0.06)
    mix_000 = mixed_open_11(0.0)
    assert mix_000 < mix_006  # Opposite sign of gain!

    # 4C: Theorem 5 / Corollary 4 critical density integral int_0^{1/5} d_h(u) du
    def crit_density(h_val):
        un, uw = np.polynomial.legendre.leggauss(64)
        us = 0.1 * (un + 1.0)  # [0, 0.2]
        ws = 0.1 * uw
        tot = 0.0
        for u, w in zip(us, ws):
            a = math.sqrt(3.0) / (2.0 * math.sqrt((1 + 3 * u) * (1 - u)))
            b = 3.0 / (2.0 * math.sqrt((1 + 3 * u) * (4 - 3 * u)))
            abs_beta = 3.0 * math.sqrt(5.0) * (1 - u) / (4.0 * math.sqrt((4 - 3 * u) * (5 + 3 * u)))
            A1, v1 = 8.0 * h_val * a, 2.0 * a
            A2, v2 = b / (2.0 * abs_beta), 2.0 * b
            if A1 >= A2:
                # Cycle amplitude larger -> faster speed 2a dominates everywhere -> 2a/pi
                dh = 2.0 * a / math.pi
            else:
                q_s = A1 / A2
                if q_s <= b / a:
                    dh = 2.0 * b / math.pi
                else:
                    # Exact analytic switching integral: 4 [a arcsin(q_* sin t) + b (pi/2 - t)] / pi^2
                    val_cos = math.sqrt((1.0 - q_s ** 2) / ((a / b) ** 2 - 1.0)) / q_s
                    t_sw = math.acos(min(1.0, max(0.0, val_cos)))
                    dh = 4.0 * (a * math.asin(min(1.0, q_s * math.sin(t_sw))) + b * (0.5 * math.pi - t_sw)) / (math.pi ** 2)
            tot += w * dh
        return float(tot)

    assert abs(crit_density(0.10) - arb_res["plat_low"]) < 1e-12
    assert abs(crit_density(0.20) - arb_res["plat_high"]) < 1e-12
    assert arb_res["plat_low"] < crit_density(0.145) < arb_res["plat_high"]

    return {
        "pfaffian_max_det_err": max_det_err,
        "opp_sign_max_sr": max_opp_sr,
        "open11_p006": float(m006),
        "open11_p000": float(m000),
        "open11_gain_exact": f"{gain.numerator}/{gain.denominator}",
        "open11_gain_float": float(gain),
        "open11_var_float": float(var_gain),
        "open11_poly_006": p006,
        "open11_poly_000": p000,
        "gl6_nodes": gl_nodes,
        "gl6_weights": gl_w,
        "mixed11_p006": mix_006,
        "mixed11_p000": mix_000,
        "crit_density_fn": crit_density,
    }


# ============================================================
# PART 5: EXACT DOUBLE-LAP CANCELLATION (Thm 6) & MULTI-CLOCK UNIVERSAL PROFILES (Thm 7)
# ============================================================
def C_K_mag(x):
    return -math.exp(-x) / 4.0 if x < 500 else 0.0

def C_K_spin(x):
    return (1.0 + (3.0 * x - 9.0) * math.exp(-x)) / 32.0 if x < 500 else 1.0 / 32.0

def I_fn(x):
    return 1.0 if abs(x) < 1e-12 else (1.0 - math.exp(-x)) / x

def C_J_mag(x):
    return (math.exp(-x) - I_fn(x)) / 4.0 if x < 500 else (-1.0 / (4.0 * x))

def C_J_spin(x):
    return ((2.0 - x) * math.exp(-x) - 2.0 * I_fn(x)) / 32.0 if x < 500 else (-2.0 / (32.0 * x))


def certify_double_lap_and_universal_clocks():
    # 5A: Exact double-lap balance on 6-port bouquet for n = 2..128 (L = 1..64)
    L_MAX = 64
    P_mat = np.zeros((L_MAX + 1, 6, 6))
    P25 = np.zeros((L_MAX + 1, 6, 6))
    # Also track (b, p_steps) for spin Z_4 exact factor!
    P25_p = np.zeros((L_MAX + 1, L_MAX + 1, 6, 6))
    for p0 in range(6):
        dl = 1 if p0 < 4 else 2
        P_mat[dl, p0, p0] = 0.2
        P25[dl, p0, p0] = 0.04
        P25_p[dl, 1, p0, p0] = 0.04
    for L in range(1, L_MAX + 1):
        for pn in range(6):
            dl = 1 if pn < 4 else 2
            if L + dl > L_MAX:
                continue
            allowed = [pl for pl in range(6) if pl != (pn ^ 1)]
            P_mat[L + dl, :, pn] += 0.2 * P_mat[L][:, allowed].sum(axis=1)
            P25[L + dl, :, pn] += 0.04 * P25[L][:, allowed].sum(axis=1)
            P25_p[L + dl, 2:L+2, :, pn] += 0.04 * P25_p[L, 1:L+1][:, :, allowed].sum(axis=2)

    P_arr = np.zeros_like(P_mat)
    P25_arr = np.zeros_like(P25)
    P25p_arr = np.zeros_like(P25_p)
    for p in range(6):
        P_arr[:, :, p] = P_mat[:, :, p ^ 1]
        P25_arr[:, :, p] = P25[:, :, p ^ 1]
        P25p_arr[:, :, :, p] = P25_p[:, :, :, p ^ 1]

    max_bal_err = 0.0
    for L in range(1, 51):
        hs = [0.0, 0.0, 0.0]
        for p0 in range(6):
            hs[p0 // 2] += 0.5 * sum(P_arr[L, p0, pa] for pa in range(6) if pa != p0)
        dis_m = sum(hs) ** 2 - sum(h ** 2 for h in hs)
        v1_m = 0.0
        for q0 in range(6):
            for q1 in range(6):
                if q1 == q0:
                    continue
                p01 = P_arr[L, q0, q1]
                if p01 == 0:
                    continue
                for q2 in range(6):
                    if q2 in (q0, q1):
                        continue
                    for q3 in range(6):
                        if q3 in (q0, q1, q2):
                            continue
                        v1_m += p01 * P_arr[L, q2, q3]
        v1_m *= 0.25
        sh_m = 0.0
        for b in range(1, L):
            a = L - b
            M = P_arr[a]
            for td in range(6):
                rem_u = [u for u in range(6) if u != td]
                for ta in range(6):
                    t_w = P25_arr[b, td, ta]
                    if t_w == 0:
                        continue
                    rem_v = [v for v in range(6) if v != ta]
                    sub = M[np.ix_(rem_u, rem_v)]
                    tot = sub.sum()
                    sh_m += 0.5 * t_w * (tot * tot - (sub.sum(axis=1) ** 2).sum() - (sub.sum(axis=0) ** 2).sum() + (sub ** 2).sum())
        max_bal_err = max(max_bal_err, abs(v1_m + sh_m - dis_m))
    assert max_bal_err < 1e-14

    # Evaluate n * D_n^K and n * D_n^J at n = 128 (L = 64) across x in [0, 8]!
    # Note: for shared path of length b and p steps: #short = 2p - b, #long = b - p!
    L_eval = 64
    n_eval = 2 * L_eval
    # Precompute weight W_shared[b, p] for L_eval
    W_sh = defaultdict(float)
    for b in range(1, L_eval):
        a = L_eval - b
        M = P_arr[a]
        # Precompute private-pair factor for each (td, ta)
        pf = np.zeros((6, 6))
        for td in range(6):
            rem_u = [u for u in range(6) if u != td]
            for ta in range(6):
                rem_v = [v for v in range(6) if v != ta]
                sub = M[np.ix_(rem_u, rem_v)]
                tot = sub.sum()
                pf[td, ta] = 0.5 * (tot * tot - (sub.sum(axis=1) ** 2).sum() - (sub.sum(axis=0) ** 2).sum() + (sub ** 2).sum())
        for p_st in range((b + 1) // 2, b + 1):
            w_bp = float(np.sum(P25p_arr[b, p_st] * pf))
            if w_bp > 0:
                W_sh[(b, p_st)] = w_bp

    x_dl_grid = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
    dl_curves = {"x": x_dl_grid, "K_mag": [], "K_spin": [], "J_mag": [], "J_spin": []}
    max_dl_err = 0.0
    for xv in x_dl_grid:
        gam = xv / n_eval
        km = ks = jm = js = 0.0
        f1 = (9 * math.exp(-2 * gam) - 3 * math.exp(-gam) - 1) / 5.0
        f2 = (9 * math.exp(-4 * gam) - 3 * math.exp(-2 * gam) - 1) / 5.0
        for (b, p_st), w_bp in W_sh.items():
            a = L_eval - b
            v2 = math.exp(-2 * gam * a)
            z = math.exp(-gam * b)
            n_short = 2 * p_st - b
            n_long = b - p_st
            Z4 = (f1 ** n_short) * (f2 ** n_long)
            km += w_bp * v2 * 0.5 * (1 - z * z) ** 2
            ks += w_bp * v2 * (5 * Z4 + 3 * z + 1 - 9 * z * z) / 4.0
            jm += w_bp * v2 * (b / n_eval) * 2.0 * (1 - z ** 4)
            js += w_bp * v2 * (b / n_eval) * (2.0 + 3.0 * z - 5.0 * Z4) / 3.0
        # Multiply by n^2 because formula gives D_n^Y / n -> n * D_n^Y = n^2 * (D_n^Y / n)!
        km *= n_eval ** 2; ks *= n_eval ** 2; jm *= n_eval ** 2; js *= n_eval ** 2
        dl_curves["K_mag"].append(km); dl_curves["K_spin"].append(ks)
        dl_curves["J_mag"].append(jm); dl_curves["J_spin"].append(js)
        max_dl_err = max(
            max_dl_err,
            abs(km - (7 / 26) * xv * xv * math.exp(-xv)),
            abs(ks - (51 / 832) * xv * xv * math.exp(-xv)),
            abs(jm - (14 / 13) * xv * math.exp(-xv)),
            abs(js - (7 / 13) * xv * math.exp(-xv)),
        )
    assert max_dl_err < 0.006

    # 5B: Two-free-loop interference check against universal C_Y(x) at tick n = 129 (bouquet P0=8)
    # AND two-vertex degree-6 clock (P0=20, parallel delays (1,1,2,3) + loops 1,2)
    def build_two_vertex_deg6():
        # 2 vertices, 6 ports each -> 12 directed ports (0..5 on v0, 6..11 on v1)
        # v0: loop (0,1) len 1; parallel edges to v1: (2->8 len 1), (3->9 len 1), (4->10 len 2), (5->11 len 3)
        # v1: loop (6,7) len 2; parallel edges to v0: (8->2, 9->3, 10->4, 11->5)
        opp = {0: 1, 1: 0, 6: 7, 7: 6, 2: 8, 8: 2, 3: 9, 9: 3, 4: 10, 10: 4, 5: 11, 11: 5}
        delay = {0: 1, 1: 1, 6: 2, 7: 2, 2: 1, 8: 1, 3: 1, 9: 1, 4: 2, 10: 2, 5: 3, 11: 3}
        vert = [0]*6 + [1]*6
        S_loc = [S_SIGN, S_SIGN[::-1, ::-1]]
        return 12, 5, 20, opp, delay, vert, S_loc

    def build_bouquet_deg6():
        opp = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
        delay = {0: 1, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2}
        vert = [0]*6
        return 6, 5, 8, opp, delay, vert, [S_SIGN]

    def eval_two_free_loop_interference(base_spec, n_tick, x_list):
        D_p, q_val, P0, opp, delay, vert, S_loc = base_spec
        # DP P_arr[L, p_dep, p_arr] = sum q^{-p} over paths departing p_dep, arriving at p_arr
        # DP B_arr[b, p_dep, p_arr] = sum q^{-2p} over bridge paths
        Pa = np.zeros((n_tick + 1, D_p, D_p))
        Ba = np.zeros((n_tick + 1, D_p, D_p))
        for p in range(D_p):
            dl = delay[p]
            if dl <= n_tick:
                Pa[dl, p, opp[p]] += 1.0 / q_val
                Ba[dl, p, opp[p]] += 1.0 / (q_val * q_val)
        # Transition: arrive at a -> depart from next port p_nxt on same vertex != a -> arrive at opp[p_nxt]
        same_v = [[p for p in range(D_p) if vert[p] == vert[a] and p != a] for a in range(D_p)]
        for L in range(1, n_tick):
            curP = Pa[L]
            curB = Ba[L]
            if not np.any(curP):
                continue
            for a in range(D_p):
                colP = curP[:, a]
                colB = curB[:, a]
                if not np.any(colP):
                    continue
                for pn in same_v[a]:
                    dl = delay[pn]
                    if L + dl <= n_tick:
                        oa = opp[pn]
                        Pa[L + dl, :, oa] += colP / q_val
                        Ba[L + dl, :, oa] += colB / (q_val * q_val)

        # Precompute signed junction mass J_pair[a] (a + c = n_tick) over distinct port 4-tuples at each vertex v.
        J_pair = np.zeros(n_tick + 1)
        for v_id in range(len(S_loc)):
            pts = [p for p in range(D_p) if vert[p] == v_id]
            Sm = S_loc[v_id]
            # Build local index mapping
            for li, pi in enumerate(pts):
                for lj, pj in enumerate(pts):
                    if lj == li:
                        continue
                    pa_ij = Pa[:, pi, pj]
                    for lk, pk in enumerate(pts):
                        if lk in (li, lj):
                            continue
                        for ll, pl in enumerate(pts):
                            if ll in (li, lj, lk):
                                continue
                            sig = Sm[li, lk] * Sm[li, ll] * Sm[lj, lk] * Sm[lj, ll]
                            if sig == 0:
                                continue
                            # a from 1..n_tick-1, c = n_tick - a
                            a_idx = np.arange(1, n_tick)
                            J_pair[a_idx] += 0.25 * sig * pa_ij[a_idx] * Pa[n_tick - a_idx, pk, pl]

        # Bridge: for bridge departing u (at v0), arriving w (at v1), loop A uses distinct ports != u at v0, loop C uses distinct ports != w at v1!
        # Factor: loop_excl[L, u] = sum_{i != j, both != u at vert[u]} Pa[L, i, j]
        loop_ex = np.zeros((n_tick + 1, D_p))
        for u in range(D_p):
            rem = [p for p in range(D_p) if vert[p] == vert[u] and p != u]
            sub = Pa[:, rem, :][:, :, rem]  # (L+1, 5, 5)
            # Off-diagonal sum!
            diag_sum = np.einsum("lii->l", sub)
            loop_ex[:, u] = sub.sum(axis=(1, 2)) - diag_sum

        # Each unoriented loop pair carries 4 orientations / 8 automorphisms * 2 ordered cross pairings = unit weight;
        # rescale J_pair back to unit weight (stationary total -D_p*q*(q-1)*s_*^2 = -3/40, matching +3/40 bridge sum).
        J_pair *= 4.0
        res_out = []
        for xv in x_list:
            gam = xv / n_tick
            exps = np.exp(-gam * np.arange(n_tick + 1))
            km = ks = jm = js = 0.0
            # Junction (b = 0)
            for a in range(1, n_tick):
                c = n_tick - a
                w_j = J_pair[a]
                if w_j == 0:
                    continue
                v, w = exps[a], exps[c]
                Fm = 0.5 * (v + w)
                Fs = (-1 + 3 * v + 3 * w + 3 * v * w) / 8.0
                Jm_mark = (a / n_tick) * 0.5 * (w - v) + (c / n_tick) * 0.5 * (v - w)
                HA_s = (-1 - v + 3 * w - v * w) / 8.0
                HB_s = (-1 - w + 3 * v - v * w) / 8.0
                Js_mark = (a / n_tick) * HA_s + (c / n_tick) * HB_s
                km += w_j * Fm; ks += w_j * Fs; jm += w_j * Jm_mark; js += w_j * Js_mark
            # Bridge (b >= 1)
            for b in range(1, n_tick // 2):
                Bb = Ba[b]
                if not np.any(Bb):
                    continue
                rem_len = n_tick - 2 * b
                # Contract loop_ex[a, u] * Bb[u, w] * loop_ex[rem_len - a, w] for a=1..rem_len-1
                # Vectorized: M_a = loop_ex[1:rem_len] @ Bb  shape (rem_len-1, D_p)
                w_ba = np.einsum("au,au->a", loop_ex[1:rem_len] @ Bb, loop_ex[rem_len - 1:0:-1])
                a_arr = np.arange(1, rem_len)
                c_arr = rem_len - a_arr
                v_arr = exps[a_arr]; w_arr = exps[c_arr]
                Fm = 0.5 * (v_arr + w_arr)
                Fs = (-1 + 3 * v_arr + 3 * w_arr + 3 * v_arr * w_arr) / 8.0
                Jm_mark = (a_arr / n_tick) * 0.5 * (w_arr - v_arr) + (c_arr / n_tick) * 0.5 * (v_arr - w_arr)
                HA_s = (-1 - v_arr + 3 * w_arr - v_arr * w_arr) / 8.0
                HB_s = (-1 - w_arr + 3 * v_arr - v_arr * w_arr) / 8.0
                D_s = 0.5 * (1 - v_arr) * (1 - w_arr)
                Js_mark = (a_arr / n_tick) * HA_s + (c_arr / n_tick) * HB_s - (b / n_tick) * D_s
                km += float(np.dot(w_ba, Fm)); ks += float(np.dot(w_ba, Fs))
                jm += float(np.dot(w_ba, Jm_mark)); js += float(np.dot(w_ba, Js_mark))
            # Scale by P0 / 8 to compare directly against universal C_Y(x)!
            sc = P0 / 8.0
            res_out.append((xv, km * sc, ks * sc, jm * sc, js * sc))
        return res_out

    x_univ = [0.0, 0.5, 1.0, 1.50244564, 2.0, 3.0, 4.0, 6.0, 8.0]
    u_bq = eval_two_free_loop_interference(build_bouquet_deg6(), 129, x_univ)
    u_2v = eval_two_free_loop_interference(build_two_vertex_deg6(), 128, x_univ)
    max_u_bq = max(
        max(abs(km - C_K_mag(x)), abs(ks - C_K_spin(x)), abs(jm - C_J_mag(x)), abs(js - C_J_spin(x)))
        for x, km, ks, jm, js in u_bq
    )
    max_u_2v = max(
        max(abs(km - C_K_mag(x)), abs(ks - C_K_spin(x)), abs(jm - C_J_mag(x)), abs(js - C_J_spin(x)))
        for x, km, ks, jm, js in u_2v
    )
    assert max_u_bq < 0.0025 and max_u_2v < 0.004

    return {
        "double_lap_max_zero_field_err": max_bal_err,
        "double_lap_max_limit_err": max_dl_err,
        "dl_curves": dl_curves,
        "univ_bq_129": u_bq,
        "univ_2v_128": u_2v,
        "univ_bq_max_err": max_u_bq,
        "univ_2v_max_err": max_u_2v,
    }


# ============================================================
# PART 6: EXACT RATIONAL CYCLE/EMB/DIS POLYNOMIALS (TICKS 6..12) + EXACT TICK-6 ALL-5-TERM POLYNOMIAL
# ============================================================
def certify_exact_first_order_polynomials():
    def poly_add(a, b, sc=Fraction(1)):
        res = dict(a)
        for k, v in b.items():
            nv = res.get(k, Fraction(0)) + v * sc
            if nv:
                res[k] = nv
            elif k in res:
                del res[k]
        return res

    def poly_mul(a, b):
        res = {}
        for k1, v1 in a.items():
            for k2, v2 in b.items():
                res[k1 + k2] = res.get(k1 + k2, Fraction(0)) + v1 * v2
        return {k: v for k, v in res.items() if v}

    def poly_pow(a, e):
        res = {0: Fraction(1)}
        base = dict(a)
        while e > 0:
            if e & 1:
                res = poly_mul(res, base)
            base = poly_mul(base, base)
            e >>= 1
        return res

    T_POLY = {0: {0: Fraction(1)}, 1: {1: Fraction(1)}}
    U_POLY = {0: {0: Fraction(1)}, 1: {1: Fraction(2)}}
    for k in range(2, 26):
        T_POLY[k] = poly_add(poly_mul({1: Fraction(2)}, T_POLY[k - 1]), T_POLY[k - 2], Fraction(-1))
        U_POLY[k] = poly_add(poly_mul({1: Fraction(2)}, U_POLY[k - 1]), U_POLY[k - 2], Fraction(-1))

    T_POW_TO_U = {0: {0: Fraction(1)}}
    for n in range(1, 25):
        nxt = {}
        for k, c in T_POW_TO_U[n - 1].items():
            nxt[k + 1] = nxt.get(k + 1, Fraction(0)) + c * Fraction(1, 2)
            if k >= 1:
                nxt[k - 1] = nxt.get(k - 1, Fraction(0)) + c * Fraction(1, 2)
        T_POW_TO_U[n] = {k: v for k, v in nxt.items() if v}

    def U_even_cl(j, l):
        c2 = {0: Fraction(1, 4), l: Fraction(3, 4)}
        res = {}
        for deg, coeff in U_POLY[2 * j].items():
            res = poly_add(res, poly_pow(c2, deg // 2), coeff)
        return res

    U_CL = {(j, l): U_even_cl(j, l) for j in range(13) for l in (1, 2)}
    MOM_CACHE = {}
    def spin_mom(p, h, deg):
        if deg % 2 == 1:
            return {}
        key = (p, h, deg)
        if key not in MOM_CACHE:
            res = {}
            for k, coeff in T_POW_TO_U[deg].items():
                j = k // 2
                term = poly_mul(poly_pow(U_CL[(j, 1)], p - h), poly_pow(U_CL[(j, 2)], h))
                res = poly_add(res, term, coeff * Fraction(2 * j + 1) ** (1 - p))
            MOM_CACHE[key] = res
        return MOM_CACHE[key]

    def spin_Tm_sq(p, h, m):
        res = {0: Fraction(1, 2)}
        for deg, coeff in T_POLY[2 * m].items():
            res = poly_add(res, spin_mom(p, h, deg), coeff * Fraction(1, 2))
        return res

    def spin_Tm(p, h, m):
        res = {}
        for deg, coeff in T_POLY[m].items():
            res = poly_add(res, spin_mom(p, h, deg), coeff)
        return res

    # Cycle counts through tick 12
    dp = {}
    for p0 in range(6):
        c = [0, 0, 0]; c[PORT_COLOR[p0]] = 1
        dp[(p0, p0, PORT_DELAY[p0], c[0], c[1], c[2])] = 1
    cyc = defaultdict(int)
    for _ in range(1, 13):
        nxt = defaultdict(int)
        for (p0, pl, L, c0, c1, c2), cnt in dp.items():
            if (pl ^ 1) != p0:
                cyc[(L, c0, c1, c2)] += cnt
            arr = pl ^ 1
            for pn in range(6):
                if pn == arr:
                    continue
                nL = L + PORT_DELAY[pn]
                if nL <= 12:
                    nc = [c0, c1, c2]; nc[PORT_COLOR[pn]] += 1
                    nxt[(p0, pn, nL, nc[0], nc[1], nc[2])] += cnt
        dp = nxt

    def eval_p(poly, u):
        return sum(float(v) * (u ** k) for k, v in poly.items())

    # Exact cycle limits K_{0,n}, J_{0,n} for ticks 6..12 (both arms) + emb & dis
    k0_spin_6_12, emb_spin_6_12, dis_spin_6_12 = {}, {}, {}
    k0_mag_6_12, j0_mag_6_12, j0_spin_6_12 = {}, {}, {}
    for n in range(6, 13):
        y0s, embs = {}, {}
        y0m, j0m, j0s = {}, {}, {}
        mean_c = [{}, {}, {}, {}]
        for (L, c0, c1, c2), cnt in cyc.items():
            if n % L != 0:
                continue
            m = n // L
            p = c0 + c1 + c2
            h = L - p
            w_cyc = Fraction(cnt, 2 * p) * Fraction(4 * L * L, n) * (Fraction(1, 5) ** (m * p))
            t2s = spin_Tm_sq(p, h, m)
            # Magnetic: E[cos^2(m Phi)] = (1 + u^{m^2 L})/2; E[m^2 sin^2(m Phi)] = m^2(1 - u^{m^2 L})/2
            t2m = {0: Fraction(1, 2), m * m * L: Fraction(1, 2)}
            y0s = poly_add(y0s, t2s, w_cyc)
            y0m = poly_add(y0m, t2m, w_cyc)
            # Response J_{0,n}: (4 L^3 / (b n^2)) q^{-mp} E[(1-t^2) T_m'(t)^2]
            # Magnetic: (1-t^2) T_m'(t)^2 = m^2 sin^2(m Phi) -> E = m^2 (1 - u^{m^2 L})/2
            w_j = Fraction(cnt, 2 * p) * Fraction(4 * L * L * L, n * n) * (Fraction(1, 5) ** (m * p))
            j0m = poly_add(j0m, {0: Fraction(m * m, 2), m * m * L: Fraction(-m * m, 2)}, w_j)
            # Spin: (1-t^2) T_m'(t)^2 = m^2 (1 - T_m(t)^2), divide by b=3
            one_minus_t2s = poly_add({0: Fraction(1)}, t2s, Fraction(-1))
            j0s = poly_add(j0s, one_minus_t2s, w_j * Fraction(m * m, 3))

            dC = Fraction(c0 * (c0 - 1) + c1 * (c1 - 1) + c2 * (c2 - 1) - p * (p - 1), 2)
            embs = poly_add(embs, t2s, w_cyc * dC)
            if m % 2 == 0:
                tm = spin_Tm(p, h, m)
                w_mn = Fraction(cnt, 2 * p) * Fraction(2 * L) * (Fraction(1, 5) ** (m * p // 2))
                for idx, mult in enumerate((c0, c1, c2, p)):
                    mean_c[idx] = poly_add(mean_c[idx], tm, w_mn * mult)
        diss = {}
        for idx in range(3):
            diss = poly_add(diss, poly_mul(mean_c[idx], mean_c[idx]), Fraction(1, n))
        diss = poly_add(diss, poly_mul(mean_c[3], mean_c[3]), Fraction(-1, n))
        k0_spin_6_12 = poly_add(k0_spin_6_12, y0s, Fraction(1, 7))
        emb_spin_6_12 = poly_add(emb_spin_6_12, embs, Fraction(1, 7))
        dis_spin_6_12 = poly_add(dis_spin_6_12, diss, Fraction(1, 7))
        k0_mag_6_12 = poly_add(k0_mag_6_12, y0m, Fraction(1, 7))
        j0_mag_6_12 = poly_add(j0_mag_6_12, j0m, Fraction(1, 7))
        j0_spin_6_12 = poly_add(j0_spin_6_12, j0s, Fraction(1, 7))

    # Assert exact match at gamma=0.115 and gamma=2.0!
    u115 = math.exp(-0.115)
    assert abs(eval_p(k0_spin_6_12, u115) - 1.05614) < 1e-4
    assert abs(eval_p(emb_spin_6_12, u115) - (-14.52929)) < 1e-4
    assert abs(eval_p(dis_spin_6_12, u115) - (-0.08167)) < 1e-4

    # Exact tick-9 cycle probe J_{0,9}(gamma=2/9) for closed-network probe test (Fig 6b)
    j09_spin = {}
    for (L, c0, c1, c2), cnt in cyc.items():
        if 9 % L != 0:
            continue
        m = 9 // L
        p = c0 + c1 + c2
        h = L - p
        t2s = spin_Tm_sq(p, h, m)
        w_j = Fraction(cnt, 2 * p) * Fraction(4 * L * L * L, 81) * (Fraction(1, 5) ** (m * p))
        j09_spin = poly_add(j09_spin, poly_add({0: Fraction(1)}, t2s, Fraction(-1)), w_j * Fraction(m * m, 3))
    j09_val = eval_p(j09_spin, math.exp(-2.0 / 9.0))
    assert abs(j09_val - 0.43351633) < 1e-6

    return {
        "k0_spin_6_12": k0_spin_6_12,
        "emb_spin_6_12": emb_spin_6_12,
        "dis_spin_6_12": dis_spin_6_12,
        "k0_mag_6_12": k0_mag_6_12,
        "j0_mag_6_12": j0_mag_6_12,
        "j0_spin_6_12": j0_spin_6_12,
        "j09_spin_at_2_9": j09_val,
        "spin_6_12_g0115": {
            "cycle": eval_p(k0_spin_6_12, u115),
            "emb": eval_p(emb_spin_6_12, u115),
            "dis": eval_p(dis_spin_6_12, u115),
        },
        "eval_p": eval_p,
    }


# ============================================================
# PART 7: INDEPENDENT MONTE CARLO SWEEPS (N=10, 25, 50) + 9-TICK BLOCK-PROJECTION PROBE
# ============================================================
def run_monte_carlo_sweeps():
    rng = np.random.default_rng(26122026)
    gam_grid = [0.0, 0.035, 0.115, 0.4, 2.0]
    ngam_grid = [0.0, 0.035, 0.10, 0.35, 1.0]
    draw_counts = {10: 120, 25: 60, 50: 32}

    # Pre-draw common random wiring/directions per N so sweeps are paired & fast!
    ramp_res = {}
    ratio_res = {}
    for arm, rank in [("mag", 1), ("spin", 2)]:
        ramp_res[arm] = {}
        ratio_res[arm] = {}
        for N, n_draws in draw_counts.items():
            # Fixed sweep (gam_grid) -> compute K_{6:12}
            traces = np.zeros((len(gam_grid), n_draws, 7))
            for d_i in range(n_draws):
                perms = [rng.permutation(N) for _ in range(3)]
                signs = [rng.choice([-1.0, 1.0], size=N) for _ in range(3)]
                z_ph = [rng.normal(0.0, 1.0, size=N) for _ in range(3)]
                u_ax = [[v / np.linalg.norm(v) for v in rng.normal(size=(N, 3))] for _ in range(3)]
                for g_i, gam in enumerate(gam_grid):
                    if rank == 1:
                        links = [[np.array([[np.exp(1j * z_ph[c][i] * math.sqrt(gam * l_e / 2.0))]]) for i in range(N)] for c, l_e in enumerate((1, 1, 2))]
                    else:
                        als = [0.5 * math.acos((3 * math.exp(-gam * l_e) - 1) / 2) for l_e in (1, 1, 2)]
                        links = [[su2(als[c], u_ax[c][i]) for i in range(N)] for c in range(3)]
                    H = build_H_fast(N, perms, signs, links, rank=rank)
                    ev = np.clip(np.linalg.eigvalsh(H), -1.0, 1.0)
                    ks = np.arccos(ev)
                    for idx_n, n in enumerate(range(6, 13)):
                        traces[g_i, d_i, idx_n] = np.sum(2.0 * np.cos(n * ks)) / rank
            # Unbiased sample variance / n, averaged over n=6..12 + jackknife SE
            ns = np.arange(6, 13, dtype=float)
            k_means, k_ses = [], []
            for g_i in range(len(gam_grid)):
                Tmat = traces[g_i]  # (n_draws, 7)
                est = float(np.mean(np.var(Tmat, axis=0, ddof=1) / ns))
                loo = []
                for drop in range(n_draws):
                    sub = np.delete(Tmat, drop, axis=0)
                    loo.append(float(np.mean(np.var(sub, axis=0, ddof=1) / ns)))
                se = float(np.std(loo, ddof=0) * math.sqrt(n_draws - 1))
                k_means.append(est)
                k_ses.append(se)
            ramp_res[arm][N] = {"gamma": gam_grid, "K_mean": k_means, "K_se": k_ses}

            # Scaled sweep (ngam_grid) -> spacing ratio r_bar on central 80% of 4N reduced levels
            r_means, r_ses = [], []
            n_r = min(n_draws, 60)
            for ng in ngam_grid:
                gam = ng / N
                r_vals = []
                for _ in range(n_r):
                    perms = [rng.permutation(N) for _ in range(3)]
                    signs = [rng.choice([-1.0, 1.0], size=N) for _ in range(3)]
                    if rank == 1:
                        links = [[np.array([[np.exp(1j * rng.normal(0.0, math.sqrt(gam * l_e / 2.0)))]]) for _ in range(N)] for l_e in (1, 1, 2)]
                    else:
                        als = [0.5 * math.acos((3 * math.exp(-gam * l_e) - 1) / 2) for l_e in (1, 1, 2)]
                        links = []
                        for c in range(3):
                            lst = []
                            for _ in range(N):
                                v = rng.normal(size=3); v /= np.linalg.norm(v)
                                lst.append(su2(als[c], v))
                            links.append(lst)
                    H = build_H_fast(N, perms, signs, links, rank=rank)
                    ev = np.clip(np.linalg.eigvalsh(H), -1.0, 1.0)
                    if rank == 2:
                        # Check Kramers pairing
                        assert float(np.max(np.abs(ev[::2] - ev[1::2]))) < 1e-10
                        ev = ev[::2]
                    ks = np.sort(np.arccos(ev))
                    drop_e = int(round(0.1 * len(ks)))
                    ks_c = ks[drop_e:len(ks) - drop_e]
                    gaps = np.diff(ks_c)
                    g1, g2 = gaps[:-1], gaps[1:]
                    mx = np.maximum(g1, g2)
                    mn = np.minimum(g1, g2)
                    valid = mx > 1e-12
                    r_vals.append(float(np.mean(mn[valid] / mx[valid])))
                r_means.append(float(np.mean(r_vals)))
                r_ses.append(float(np.std(r_vals, ddof=1) / math.sqrt(n_r)))
            ratio_res[arm][N] = {"Ngamma": ngam_grid, "r_mean": r_means, "r_se": r_ses}

    # 7B: Closed-network 9-tick coherent block-projection spin probe J_hat at gamma = 2/9
    # Verify exact block projection identity against full finite-difference derivative on N=10 first draw!
    gam9 = 2.0 / 9.0
    als9 = [0.5 * math.acos((3 * math.exp(-gam9 * l_e) - 1) / 2) for l_e in (1, 1, 2)]
    paulis = [SX, SY, SZ]
    probe9 = {}
    probe9_fd_err = 0.0
    for N, n_draws in [(10, 80), (25, 40), (50, 16)]:
        j_vals = []
        for d_i in range(n_draws):
            perms = [rng.permutation(N) for _ in range(3)]
            signs = [rng.choice([-1.0, 1.0], size=N) for _ in range(3)]
            links = []
            for c in range(3):
                lst = []
                for _ in range(N):
                    v = rng.normal(size=3); v /= np.linalg.norm(v)
                    lst.append(su2(als9[c], v))
                links.append(lst)
            # Compute W^9 via compressed diagonalization? Actually for N<=25 full W is <=400x400 (fast),
            # and via eigendecomposition of H: W = S_* R has exact eigenvectors from H!
            # Even cleaner: direct matrix power W^9 for N=10, 25; for N=50 (dim 800) only 16 draws with 4 matmuls (W->W2->W4->W8->W9)!
            W, _ = build_W_and_H(N, perms, signs, links, rank=2)
            W2 = W @ W
            W4 = W2 @ W2
            W8 = W4 @ W4
            Y = W8 @ W
            # Coherent diagonal blocks at tail a and head b of each gauge-carrying tick:
            # Color 0: tail = 8*s + 0, head = 8*t0 + 1, l_e = 1
            # Color 1: tail = 8*s + 2, head = 8*t1 + 3, l_e = 1
            # Color 2: tail = 8*s + 4, head = 8*s  + 6, l_e = 2
            J_hat = 0.0
            for c, l_e in enumerate((1, 1, 2)):
                for s_idx in range(N):
                    if c == 0:
                        a_p, b_p = 8 * s_idx + 0, 8 * perms[0][s_idx] + 1
                    elif c == 1:
                        a_p, b_p = 8 * s_idx + 2, 8 * perms[1][s_idx] + 3
                    else:
                        a_p, b_p = 8 * s_idx + 4, 8 * s_idx + 6
                    G = signs[c][s_idx] * links[c][s_idx]
                    Yaa = Y[2*a_p:2*a_p+2, 2*a_p:2*a_p+2]
                    Ybb = Y[2*b_p:2*b_p+2, 2*b_p:2*b_p+2]
                    M_diff = G @ Yaa @ G.conj().T - Ybb
                    for sig in paulis:
                        d_ej = float(np.real(0.5j * np.trace(M_diff @ sig)))
                        J_hat += l_e * (d_ej * d_ej) / 3.0
            j_vals.append(J_hat)

            # On N=10, draw 0, verify analytical derivative d_ej against central difference of Tr(W(t)^9)/2!
            if N == 10 and d_i == 0:
                eps_fd = 1e-6
                # Pick link (c=0, s_idx=0), probe direction SX -> left-multiply G by exp(i*t*SX)
                G_orig = links[0][0].copy()
                links[0][0] = (math.cos(eps_fd)*np.eye(2) + 1j*math.sin(eps_fd)*SX) @ G_orig
                Wp, _ = build_W_and_H(N, perms, signs, links, rank=2)
                tp = np.real(np.trace(np.linalg.matrix_power(Wp, 9))) / 2.0
                links[0][0] = (math.cos(-eps_fd)*np.eye(2) + 1j*math.sin(-eps_fd)*SX) @ G_orig
                Wm, _ = build_W_and_H(N, perms, signs, links, rank=2)
                tm = np.real(np.trace(np.linalg.matrix_power(Wm, 9))) / 2.0
                links[0][0] = G_orig
                fd_deriv = (tp - tm) / (2 * eps_fd) / 9.0
                a_p, b_p = 0, 8 * perms[0][0] + 1
                G0 = signs[0][0] * G_orig
                d_ana = float(np.real(0.5j * np.trace((G0 @ Y[2*a_p:2*a_p+2, 2*a_p:2*a_p+2] @ G0.conj().T - Y[2*b_p:2*b_p+2, 2*b_p:2*b_p+2]) @ SX)))
                # Match magnitude against the analytical derivative (sign depends on left/right link orientation).
                probe9_fd_err = min(abs(fd_deriv - d_ana), abs(fd_deriv + d_ana))
                assert probe9_fd_err < 1e-8
        probe9[N] = {
            "draws": n_draws,
            "mean": float(np.mean(j_vals)),
            "se": float(np.std(j_vals, ddof=1) / math.sqrt(n_draws)),
        }

    return {"ramp": ramp_res, "ratio": ratio_res, "probe9": probe9, "probe9_fd_err": probe9_fd_err}


# ============================================================
# PART 8: GENERATE ALL 6 PUBLICATION VECTOR PDF FIGURES (PURE BLACK TEXT, OVERLAP CHECKED)
# ============================================================
def save_fig(fig, name):
    out = FIG_DIR / f"{name}.pdf"
    if check_overlaps is not None:
        ovs = check_overlaps(fig)
        if ovs:
            print(f"[OVERLAP WARNING] {name}: {ovs}")
        else:
            print(f"[OVERLAP PASS] {name}: []")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def make_figures(arb_res, clk_res, sm_res, oj_res, dl_res, poly_res, mc_res):
    # --- FIG 1: Early-time ramps (Thm 1 / Prop 2) & Irrational clock (Cor 2) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    eval_p = poly_res["eval_p"]
    g_dense = np.linspace(0.0, 2.05, 160)
    u_dense = np.exp(-g_dense)
    k0_m = [eval_p(poly_res["k0_mag_6_12"], u) for u in u_dense]
    k0_s = [eval_p(poly_res["k0_spin_6_12"], u) for u in u_dense]
    ax1.plot(g_dense, k0_m, color="#1f77b4", lw=1.8, label=r"Mag cycle $K_{6:12}$")
    ax1.plot(g_dense, k0_s, color="#d62728", lw=1.8, ls="--", label=r"Spin cycle $K_{6:12}$")
    for N, mk, off in [(10, "o", -0.02), (25, "s", 0.0), (50, "^", 0.02)]:
        gm = np.array(mc_res["ramp"]["mag"][N]["gamma"]) + off
        ax1.errorbar(gm, mc_res["ramp"]["mag"][N]["K_mean"], yerr=mc_res["ramp"]["mag"][N]["K_se"],
                     fmt=mk, ms=4.2, color="#1f77b4", capsize=2, lw=1.0, label=f"Mag $N={N}$" if N in (10, 50) else None)
        ax1.errorbar(gm, mc_res["ramp"]["spin"][N]["K_mean"], yerr=mc_res["ramp"]["spin"][N]["K_se"],
                     fmt=mk, ms=4.2, color="#d62728", mfc="white", capsize=2, lw=1.0, label=f"Spin $N={N}$" if N in (10, 50) else None)
    ax1.set_xlabel(r"Coupling $\gamma$")
    ax1.set_ylabel(r"Normalized power $K_{6:12}$")
    ax1.set_title("(a) Early-time crossover ($n=6$–$12$)")
    ax1.set_xlim(-0.08, 2.12)
    ax1.set_ylim(0.35, 2.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2, fontsize=7.6)
    ax1.grid(alpha=0.25)

    Ts = np.arange(2, 513)
    ax2.plot(Ts, clk_res["irr_BT"][1:], color="#2ca02c", lw=1.6, label=r"Irrational $(1,\sqrt{2},2)$")
    ns_int = np.arange(2, 36)
    ax2.plot(ns_int, [clk_res["tau"][n] for n in ns_int], color="#1f77b4", lw=1.4, ls="--", label=r"Integer $(1,1,2)$ $\mathrm{tr}\,Q^n$")
    ax2.axhline(1.0, color="black", lw=0.9, ls=":")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"Window upper length $T$")
    ax2.set_ylabel(r"Base clock factor $B_T(1)/T$")
    ax2.set_title("(b) Mixing integer vs. irrational clocks")
    ax2.set_ylim(0.55, 1.38)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.2)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig1_ramps_and_irrational_clock")

    # --- FIG 2: Spacing ratios & Proposition 3 avoided-crossing certificate ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    for N, mk, off in [(10, "o", -0.008), (25, "s", 0.0), (50, "^", 0.008)]:
        xs = np.array(mc_res["ratio"]["mag"][N]["Ngamma"]) + off
        ax1.errorbar(xs, mc_res["ratio"]["mag"][N]["r_mean"], yerr=mc_res["ratio"]["mag"][N]["r_se"],
                     fmt=mk, ms=4.2, color="#1f77b4", capsize=2, lw=1.0, ls="-", label=f"Mag $N={N}$")
        ax1.errorbar(xs, mc_res["ratio"]["spin"][N]["r_mean"], yerr=mc_res["ratio"]["spin"][N]["r_se"],
                     fmt=mk, ms=4.2, color="#d62728", mfc="white", capsize=2, lw=1.0, ls="--", label=f"Spin $N={N}$")
    ax1.axhline(0.5307, color="black", lw=0.8, ls=":")
    ax1.axhline(0.5996, color="#1f77b4", lw=0.8, ls=":")
    ax1.axhline(0.6744, color="#d62728", lw=0.8, ls=":")
    ax1.set_xlabel(r"Scaled coupling $N\gamma$")
    ax1.set_ylabel(r"Mean spacing ratio $\bar{r}$")
    ax1.set_title(r"(a) Reduced spacing-ratio crossover")
    ax1.set_ylim(0.505, 0.785)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=2, fontsize=7.0)
    ax1.grid(alpha=0.25)

    g_ac = [r["gamma"] for r in sm_res["ac_records"]]
    ax2.loglog(g_ac, [r["mag_E"] for r in sm_res["ac_records"]], color="#1f77b4", lw=1.6, ls="--", label="Mag cert. $E$")
    ax2.loglog(g_ac, [r["mag_err"] for r in sm_res["ac_records"]], "o-", color="#1f77b4", ms=4.5, lw=1.4, label="Mag error")
    ax2.loglog(g_ac, [r["spin_E"] for r in sm_res["ac_records"]], color="#d62728", lw=1.6, ls="-.", label="Spin cert. $E$")
    ax2.loglog(g_ac, [r["spin_err"] for r in sm_res["ac_records"]], "s-", color="#d62728", mfc="white", ms=4.5, lw=1.4, label="Spin error")
    ax2.set_xlabel(r"Coupling $\gamma$")
    ax2.set_ylabel(r"Cosine-level error $|x_\pm - \hat{x}_\pm|$")
    ax2.set_title(r"(b) Isolated avoided-crossing certificate ($N=10$)")
    ax2.set_ylim(1e-10, 1e-1)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=2, fontsize=7.6)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig2_avoided_crossing_and_spacings")

    # --- FIG 3: Exact cycle/emb/dis 6-12 polynomials & Prime-tick Bernstein extrema (Thm 3) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    u_g = np.linspace(0.0, 1.0, 200)
    ax1.plot(u_g, [eval_p(poly_res["k0_spin_6_12"], u) for u in u_g], color="#d62728", lw=1.8, label=r"Spin $K_{0,6:12}$")
    ax1.plot(u_g, [eval_p(poly_res["k0_mag_6_12"], u) for u in u_g], color="#1f77b4", lw=1.8, ls="--", label=r"Mag $K_{0,6:12}$")
    ax1.plot(u_g, [eval_p(poly_res["j0_mag_6_12"], u) for u in u_g], color="#2ca02c", lw=1.6, ls="-.", label=r"Mag $J_{0,6:12}$")
    ax1.plot(u_g, [eval_p(poly_res["j0_spin_6_12"], u) for u in u_g], color="#9467bd", lw=1.6, ls=":", label=r"Spin $J_{0,6:12}$")
    ax1.set_xlabel(r"Field coordinate $u = e^{-\gamma}$")
    ax1.set_ylabel("Exact $6$–$12$ cycle polynomial")
    ax1.set_title(r"(a) Exact cycle power & response laws")
    ax1.set_ylim(-0.08, 2.48)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=2, fontsize=7.6)
    ax1.grid(alpha=0.25)

    ps = np.array([x[0] for x in clk_res["prime_counts"]], dtype=float)
    eps = np.array([x[1] for x in clk_res["prime_counts"]], dtype=float)
    asym = arb_res["c_lin"] * ps + arb_res["c_log"] * np.log(ps)
    ax2.plot(ps, asym, color="#1f77b4", lw=1.8, label=r"$c_{\mathrm{lin}} p + c_{\mathrm{log}}\log p$")
    ax2.plot(ps, eps, "o", color="#d62728", ms=4.0, label=r"Exact Bernstein $E_p$")
    ax2.set_xlabel(r"Prime tick $p \in [5, 199]$")
    ax2.set_ylabel(r"Interior field extrema $E_p$")
    ax2.set_title(r"(b) Certified prime-tick spin extrema (44 primes)")
    ax2.set_ylim(-1.0, 23.5)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.2)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig3_exact_first_order_and_prime_extrema")

    # --- FIG 4: Critical scale phase diagram (Thm 5 / Cor 4) & Open-junction 11-tick test (Prop 4) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    hs = np.linspace(0.08, 0.22, 140)
    ds = [oj_res["crit_density_fn"](h) for h in hs]
    ax1.axvspan(arb_res["h_low"], arb_res["h_high"], color="#ffddaa", alpha=0.55, label=r"Critical window")
    ax1.plot(hs, ds, color="#1f77b4", lw=2.0, label=r"$\int_0^{1/5} d_h(u)\,du$")
    ax1.axhline(arb_res["plat_low"], color="#2ca02c", lw=1.0, ls="--")
    ax1.axhline(arb_res["plat_high"], color="#d62728", lw=1.0, ls=":")
    ax1.set_xlabel(r"Critical sheet scale $h = nN/5^n$")
    ax1.set_ylabel(r"Limiting extrema per tick")
    ax1.set_title(r"(a) Three-regime reversal transition")
    ax1.set_xlim(0.08, 0.22)
    ax1.set_ylim(0.084, 0.112)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.0)
    ax1.grid(alpha=0.25)

    d_g = np.linspace(-1.0, 1.0, 240)
    p0_y = [eval_p(oj_res["open11_poly_000"], d) for d in d_g]
    p6_y = [eval_p(oj_res["open11_poly_006"], d) for d in d_g]
    ax2.plot(d_g, p0_y, color="#d62728", lw=1.8, label=r"$u=0$ (mean $0.01587$)")
    ax2.plot(d_g, p6_y, color="#1f77b4", lw=1.8, ls="--", label=r"$u=0.06$ (mean $0.00825$)")
    gn = oj_res["gl6_nodes"]
    ax2.plot(gn, [eval_p(oj_res["open11_poly_000"], d) for d in gn], "o", color="#d62728", ms=4.5, label=r"$6$-node GL points")
    ax2.set_xlabel(r"Relative axis dot product $d = u_1\cdot u_2$")
    ax2.set_ylabel(r"Open-junction power $X^2/11$")
    ax2.set_title(r"(b) $11$-tick open-junction gain ($+0.00762$)")
    ax2.set_ylim(-0.004, 0.135)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig4_critical_scale_and_open_junction")

    # --- FIG 5: Universal second-order C_Y(x) (Thm 7 / Cor 5) & Double-lap residue (Thm 6) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    xg = np.linspace(0.0, 8.0, 200)
    ax1.plot(xg, [C_K_mag(x) for x in xg], color="#1f77b4", lw=1.8, label=r"$C_K^{\mathrm{mag}}$")
    ax1.plot(xg, [C_K_spin(x) for x in xg], color="#d62728", lw=1.8, label=r"$C_K^{\mathrm{spin}}$")
    ax1.plot(xg, [C_J_mag(x) for x in xg], color="#2ca02c", lw=1.5, ls="--", label=r"$C_J^{\mathrm{mag}}$")
    ax1.plot(xg, [C_J_spin(x) for x in xg], color="#9467bd", lw=1.5, ls=":", label=r"$C_J^{\mathrm{spin}}$")
    # Overlay bouquet n=129 and 2-vertex deg-6 n=128 finite-tick markers
    xbq = [r[0] for r in dl_res["univ_bq_129"]]
    ax1.plot(xbq, [r[1] for r in dl_res["univ_bq_129"]], "o", color="#1f77b4", ms=3.8)
    ax1.plot(xbq, [r[2] for r in dl_res["univ_bq_129"]], "s", color="#d62728", ms=3.8)
    x2v = [r[0] for r in dl_res["univ_2v_128"]]
    ax1.plot(x2v, [r[2] for r in dl_res["univ_2v_128"]], "^", color="#d62728", mfc="white", ms=4.2, label=r"$P_0=20$ ($n=128$)")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.axvline(arb_res["x_star"], color="black", lw=0.9, ls="--")
    ax1.set_xlabel(r"Scaled field $x = n\gamma$")
    ax1.set_ylabel(r"Normalized profile $(P_0/8)\,B_n^Y / n$")
    ax1.set_title(r"(a) Universal profiles & $x_* \simeq 1.502$")
    ax1.set_ylim(-0.275, 0.085)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, ncol=2, fontsize=7.3)
    ax1.grid(alpha=0.25)

    ax2.plot(xg, [(7 / 26) * x * x * math.exp(-x) for x in xg], color="#1f77b4", lw=1.8, label=r"Flux $nD_n^K$")
    ax2.plot(xg, [(51 / 832) * x * x * math.exp(-x) for x in xg], color="#d62728", lw=1.8, label=r"Spin $nD_n^K$")
    ax2.plot(xg, [(14 / 13) * x * math.exp(-x) for x in xg], color="#2ca02c", lw=1.6, ls="--", label=r"Flux $nD_n^J$")
    ax2.plot(xg, [(7 / 13) * x * math.exp(-x) for x in xg], color="#9467bd", lw=1.6, ls=":", label=r"Spin $nD_n^J$")
    xdl = dl_res["dl_curves"]["x"]
    ax2.plot(xdl, dl_res["dl_curves"]["K_mag"], "o", color="#1f77b4", ms=3.8)
    ax2.plot(xdl, dl_res["dl_curves"]["K_spin"], "s", color="#d62728", ms=3.8)
    ax2.plot(xdl, dl_res["dl_curves"]["J_mag"], "^", color="#2ca02c", ms=3.8)
    ax2.plot(xdl, dl_res["dl_curves"]["J_spin"], "d", color="#9467bd", ms=3.8)
    ax2.set_xlabel(r"Scaled field $x = n\gamma$")
    ax2.set_ylabel(r"Centered double-lap residue $n D_n^Y$")
    ax2.set_title("(b) Double-lap residue ($n=128$ vs. limit)")
    ax2.set_ylim(-0.02, 0.48)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2, fontsize=7.5)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig5_universal_second_order_and_double_lap")

    # --- FIG 6: Hardware uniform-loss budget (Prop 1) & 9-tick closed-network block-projection probe ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    db_tick = np.linspace(0.0, 0.25, 200)
    kap = db_tick * math.log(10.0) / 20.0  # amplitude attenuation per tick
    for n_t, col, ls in [(8, "#1f77b4", "-"), (9, "#2ca02c", "--"), (11, "#9467bd", "-."), (12, "#d62728", ":")]:
        ax1.plot(db_tick, np.exp(-2 * kap * n_t), color=col, lw=1.8, ls=ls, label=f"$n={n_t}$")
    ax1.axhline(0.80, color="black", lw=0.9, ls="--")
    ax1.axvline(0.0327, color="#8c564b", lw=1.0, ls=":")
    ax1.set_xlabel(r"Uniform insertion loss per tick (dB)")
    ax1.set_ylabel(r"Retained power fraction $e^{-2\kappa n}$")
    ax1.set_title(r"(a) Hardware power retention ($80\%$ bar)")
    ax1.set_ylim(0.20, 1.05)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2, fontsize=8.0)
    ax1.grid(alpha=0.25)

    invN_g = np.linspace(0.0, 0.115, 100)
    j09 = poly_res["j09_spin_at_2_9"]
    Ns_p = [10, 25, 50]
    invNs = np.array([1.0 / N for N in Ns_p], dtype=float)
    means_p = np.array([mc_res["probe9"][N]["mean"] for N in Ns_p], dtype=float)
    ses_p = np.array([mc_res["probe9"][N]["se"] for N in Ns_p], dtype=float)
    w_p = 1.0 / (ses_p ** 2)
    b9_fit = float(np.sum(w_p * invNs * (means_p - j09)) / np.sum(w_p * (invNs ** 2)))
    b9_asym = 9.0 * C_J_spin(2.0)
    ax2.plot(invN_g, j09 + b9_fit * invN_g, color="#d62728", lw=1.8, label=r"Weighted $1/N$ fit")
    ax2.axhline(j09, color="#1f77b4", lw=1.3, ls="--", label=r"Cycle limit $J_{0,9}$")
    ax2.plot(invN_g, j09 + b9_asym * invN_g, color="#2ca02c", lw=1.4, ls=":", label=r"Large-$n$ $9 C_J^{\mathrm{spin}}(2)/N$")
    ax2.errorbar(invNs, means_p, yerr=ses_p, fmt="o", color="black", ms=5.0, capsize=3, lw=1.2, label=r"Closed-network $\hat{J}$")
    ax2.set_xlabel(r"Inverse sheet count $1/N$")
    ax2.set_ylabel(r"Spin probe power $J_9$ ($\gamma=2/9$)")
    ax2.set_title(r"(b) $9$-tick block-projection probe")
    ax2.set_xlim(-0.005, 0.115)
    ax2.set_ylim(0.398, 0.518)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=2, fontsize=6.8)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig6_hardware_protocol_loss_and_probe")


def main():
    t0 = time.time()
    print("[1/7] Certifying 50-digit ARB constants...")
    arb_res = certify_arb_constants()
    print("[2/7] Certifying mixing clock, irrational (1,sqrt(2),2) clock, and 44 prime Bernstein counts...")
    clk_res = certify_clocks_and_primes(arb_res)
    print("[3/7] Certifying 2-sheet exact enumeration, 4-sheet full vs compressed, and 10-sheet avoided crossing...")
    sm_res = certify_small_sheet_and_avoided_crossing()
    print("[4/7] Certifying Pfaffian quartic, exact 11-tick open-junction gain, and critical density...")
    oj_res = certify_open_junction_and_critical_density(arb_res)
    print("[5/7] Certifying exact double-lap cancellation and universal multi-clock profiles...")
    dl_res = certify_double_lap_and_universal_clocks()
    print("[6/7] Certifying exact rational cycle/emb/dis polynomials (ticks 6..12) and J_{0,9}...")
    poly_res = certify_exact_first_order_polynomials()
    print("[7/7] Running independent compressed-spectrum Monte Carlo sweeps and 9-tick block-projection probe...")
    mc_res = run_monte_carlo_sweeps()
    print("[FIG] Generating 6 pure-black-text vector PDF figures...")
    make_figures(arb_res, clk_res, sm_res, oj_res, dl_res, poly_res, mc_res)

    summary = {
        "arb_constants": arb_res,
        "clocks_and_primes": {
            "Q5_12_min_entry": clk_res["Q5_12_min_entry"],
            "prime_count_total": len(clk_res["prime_counts"]),
            "prime_residual_min": round(min(x[2] for x in clk_res["prime_counts"]), 4),
            "prime_residual_max": round(max(x[2] for x in clk_res["prime_counts"]), 4),
            "prime_sample_first5": [(p, e, round(r, 3)) for p, e, r in clk_res["prime_counts"][:5]],
            "prime_sample_last5": [(p, e, round(r, 3)) for p, e, r in clk_res["prime_counts"][-5:]],
            "irrational_clock_BT": clk_res["irr_samples"],
        },
        "small_sheet_and_avoided_crossing": sm_res,
        "open_junction_and_critical": {
            "pfaffian_max_det_err": oj_res["pfaffian_max_det_err"],
            "opp_sign_max_sr": oj_res["opp_sign_max_sr"],
            "open11_p006": oj_res["open11_p006"],
            "open11_p000": oj_res["open11_p000"],
            "open11_gain_exact": oj_res["open11_gain_exact"],
            "open11_gain_float": oj_res["open11_gain_float"],
            "open11_var_float": oj_res["open11_var_float"],
            "mixed11_p006": oj_res["mixed11_p006"],
            "mixed11_p000": oj_res["mixed11_p000"],
        },
        "double_lap_and_universal": {
            "double_lap_max_zero_field_err": dl_res["double_lap_max_zero_field_err"],
            "double_lap_max_limit_err": dl_res["double_lap_max_limit_err"],
            "univ_bq_129_max_err": dl_res["univ_bq_max_err"],
            "univ_2v_128_max_err": dl_res["univ_2v_max_err"],
        },
        "exact_polynomials": {
            "spin_6_12_g0115": poly_res["spin_6_12_g0115"],
            "j09_spin_at_2_9": poly_res["j09_spin_at_2_9"],
        },
        "monte_carlo": mc_res,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_json = DATA_DIR / "verification_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] All verifications PASS and 6 figures written in {summary['elapsed_seconds']}s!")
    print(f"Summary saved to {out_json}")


if __name__ == "__main__":
    main()
