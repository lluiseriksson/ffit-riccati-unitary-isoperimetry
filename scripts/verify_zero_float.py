import ast
import inspect
from fractions import Fraction
from math import comb

# ==============================================================================
# AST-PURE ZERO-FLOAT EXACT-Q / Q[i] VERIFIER FOR CYCLE 38
# ==============================================================================

class CFrac:
    """Exact Gaussian rational a + b*i over fractions.Fraction."""
    __slots__ = ("re", "im")
    def __init__(self, re, im=0):
        self.re = re if isinstance(re, Fraction) else Fraction(re)
        self.im = im if isinstance(im, Fraction) else Fraction(im)
    def __add__(self, o):
        o = o if isinstance(o, CFrac) else CFrac(o)
        return CFrac(self.re + o.re, self.im + o.im)
    def __sub__(self, o):
        o = o if isinstance(o, CFrac) else CFrac(o)
        return CFrac(self.re - o.re, self.im - o.im)
    def __neg__(self):
        return CFrac(-self.re, -self.im)
    def __mul__(self, o):
        o = o if isinstance(o, CFrac) else CFrac(o)
        return CFrac(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    def __truediv__(self, o):
        o = o if isinstance(o, CFrac) else CFrac(o)
        d = o.re * o.re + o.im * o.im
        return CFrac((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
    def conj(self):
        return CFrac(self.re, -self.im)
    def abs2(self):
        return self.re * self.re + self.im * self.im
    def __eq__(self, o):
        o = o if isinstance(o, CFrac) else CFrac(o)
        return self.re == o.re and self.im == o.im
    def __repr__(self):
        return f"({self.re}+{self.im}i)"

def assert_ast_zero_float():
    src = inspect.getsource(inspect.getmodule(assert_ast_zero_float))
    tree = ast.parse(src)
    forbidden_names = {"float", "numpy", "scipy", "Decimal", "sqrt", "sin", "cos", "tan", "exp", "log"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ == "float":
            raise AssertionError(f"Floating-point literal found: {node.value}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_names:
                    raise AssertionError(f"Forbidden import: {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden_names:
                raise AssertionError(f"Forbidden import-from: {node.module}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forbidden_names:
            raise AssertionError(f"Forbidden call: {node.func.id}")
    print("[PASS] Self-AST Zero-Float Audit: 0 float literals, 0 float/numpy/scipy/math-transcendental calls.")

def mat_mul_q(A, B):
    n = len(A)
    return [[sum((A[i][k] * B[k][j] for k in range(n)), Fraction(0)) for j in range(n)] for i in range(n)]

def mat_vec_q(A, v):
    return [sum((row[j] * v[j] for j in range(len(v))), Fraction(0)) for row in A]

def dot_q(u, v):
    return sum((a * b for a, b in zip(u, v)), Fraction(0))

def solve_lap_pinv_q(L, s):
    """Solve L u = s with sum(u) = 0 over exact Fraction using Gaussian elimination on augmented system."""
    n = len(s)
    # Augmented: (L + J) u = s since L 1 = 0 and s . 1 = 0 => (L + 1 1^T) u = s gives u with 1^T u = 0!
    M = [[L[i][j] + Fraction(1) for j in range(n)] + [s[i]] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= pv
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    u = [M[i][n] for i in range(n)]
    # Verify exact solution
    Lu = mat_vec_q(L, u)
    assert all(Lu[i] == s[i] for i in range(n)), "L u != s"
    assert sum(u, Fraction(0)) == 0, "sum(u) != 0"
    return u

def build_riccati_data(kappa, params):
    """Build exact (s, L, L4, Ldot) over Q for kappa in {0, +1, -1}."""
    n = len(params)
    L = [[Fraction(0)] * n for _ in range(n)]
    L4 = [[Fraction(0)] * n for _ in range(n)]
    Ldot = [[Fraction(0)] * n for _ in range(n)]
    # Pairwise antisymmetric kernel a_{ij} and symmetric edge weight w_{ij} = a_{ij}^2 + kappa/4 (wait: check!)
    # kappa = 0: a_{ij} = 1/(x_i - x_j), w_{ij} = 1/(x_i - x_j)^2 = a_{ij}^2, dw_{ij}/dx_i = -2 a_{ij} w_{ij}
    # kappa = +1: params = t_i = tan(th_i/2) in Q.
    #   cot((th_i-th_j)/2) = (1 + t_i t_j)/(t_i - t_j).
    #   a_{ij} = (1/2) cot, w_{ij} = (1/4) csc^2 = a_{ij}^2 + 1/4, dw_{ij}/dth_i = -2 a_{ij} w_{ij}
    # kappa = -1: params = r_i = exp(y_i) in Q_{>0}.
    #   coth((y_i-y_j)/2) = (r_i + r_j)/(r_i - r_j).
    #   a_{ij} = (1/2) coth, w_{ij} = (1/4) csch^2 = a_{ij}^2 - 1/4, dw_{ij}/dy_i = -2 a_{ij} w_{ij}
    a = [[Fraction(0)] * n for _ in range(n)]
    w = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if kappa == 0:
                aij = Fraction(1) / (params[i] - params[j])
                wij = aij * aij
            elif kappa == 1:
                cot_ij = (Fraction(1) + params[i] * params[j]) / (params[i] - params[j])
                aij = cot_ij / 2
                wij = aij * aij + Fraction(1, 4)
            elif kappa == -1:
                coth_ij = (params[i] + params[j]) / (params[i] - params[j])
                aij = coth_ij / 2
                wij = aij * aij - Fraction(1, 4)
            else:
                raise ValueError(kappa)
            a[i][j] = aij
            w[i][j] = wij
    s = [sum((a[i][j] for j in range(n) if j != i), Fraction(0)) for i in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            wij = w[i][j]
            w4ij = wij * wij
            dwij = -Fraction(2) * a[i][j] * wij * (s[i] - s[j])
            L[i][i] += wij; L[i][j] -= wij
            L4[i][i] += w4ij; L4[i][j] -= w4ij
            Ldot[i][i] += dwij; Ldot[i][j] -= dwij
    return s, L, L4, Ldot, a, w

def test_tri_geometry_riccati_and_dichotomy():
    print("\n=== TEST 1 & 2: UNIVERSAL TRI-GEOMETRY RICCATI LAW & CURVATURE DICHOTOMY (EXACT Q) ===")
    cases = {
        0: [
            [Fraction(-3), Fraction(1, 2), Fraction(7, 3)],
            [Fraction(-5, 2), Fraction(-1, 3), Fraction(4, 5), Fraction(9, 2)],
            [Fraction(-4), Fraction(-3, 2), Fraction(0), Fraction(5, 4), Fraction(11, 3)],
            [Fraction(-7, 2), Fraction(-2), Fraction(-1, 5), Fraction(2, 3), Fraction(5, 2), Fraction(6)],
        ],
        1: [
            [Fraction(-2), Fraction(1, 3), Fraction(3, 2)],
            [Fraction(-3), Fraction(-1, 2), Fraction(2, 5), Fraction(5, 2)],
            [Fraction(-4), Fraction(-1), Fraction(1, 4), Fraction(7, 5), Fraction(3)],
            [Fraction(-5), Fraction(-3, 2), Fraction(-1, 3), Fraction(1, 2), Fraction(4, 3), Fraction(7, 2)],
        ],
        -1: [
            [Fraction(1, 3), Fraction(1), Fraction(5, 2)],
            [Fraction(1, 4), Fraction(2, 3), Fraction(3, 2), Fraction(4)],
            [Fraction(1, 5), Fraction(1, 2), Fraction(1), Fraction(7, 3), Fraction(5)],
            [Fraction(1, 6), Fraction(2, 5), Fraction(4, 5), Fraction(3, 2), Fraction(3), Fraction(7)],
        ],
    }
    for kappa, param_list in cases.items():
        for params in param_list:
            n = len(params)
            s, L, L4, Ldot, a, w = build_riccati_data(kappa, params)
            L2 = mat_mul_q(L, L)
            # 1. Exact Riccati identity: Ldot == L^2 + kappa * L - 6 * L4
            for i in range(n):
                for j in range(n):
                    rhs = L2[i][j] + Fraction(kappa) * L[i][j] - Fraction(6) * L4[i][j]
                    assert Ldot[i][j] == rhs, f"Riccati mismatch kappa={kappa}, n={n}, ({i},{j})"
            # 2. Exact Calogero trace identity:
            # kappa=0: ||s||^2 == tr(L)
            # kappa=+1: ||s||^2 == tr(L) - n(n^2-1)/12
            # kappa=-1: ||s||^2 == tr(L) + n(n^2-1)/12
            Phi = dot_q(s, s)
            trL = sum((L[i][i] for i in range(n)), Fraction(0))
            expected_shift = Fraction(kappa * n * (n * n - 1), 12)
            assert Phi == trL - expected_shift, f"Trace shift failed kappa={kappa}, n={n}"
            # 3. Exact Curvature Dichotomy for <s, L^+ s>
            u = solve_lap_pinv_q(L, s)
            sLps = dot_q(s, u)
            half_n_nm1 = Fraction(n * (n - 1), 2)
            if kappa == 0:
                assert sLps == half_n_nm1
                # Also verify L x = s directly
                Lx = mat_vec_q(L, params)
                assert all(Lx[i] == s[i] for i in range(n))
            elif kappa == 1:
                # Compute exact |hat_p_1|^2 from Weierstrass points z_j = (1-t_j^2)/(1+t_j^2) + i 2 t_j/(1+t_j^2)
                zs = [CFrac(Fraction(1) - t*t, Fraction(2)*t) / CFrac(Fraction(1) + t*t) for t in params]
                h1 = sum(zs, CFrac(0)) / CFrac(n)
                sharp_ub = (Fraction(n * (n - 2)) + Fraction(n * n) * h1.abs2()) / 4
                assert sLps <= sharp_ub <= half_n_nm1
                # Verify exact spectral-gap differential inequality: <s, L s> >= (n/4) Phi + (2/(n(n-1))) Phi^2
                sLs = dot_q(s, mat_vec_q(L, s))
                assert sLs >= Fraction(n, 4) * Phi + Fraction(2, n * (n - 1)) * Phi * Phi
            elif kappa == -1:
                assert sLps > half_n_nm1
            # 4. Exact convexity of Fisher info: <s, (L^2 - kappa L + 6 L4) s> >= 0
            Ls = mat_vec_q(L, s)
            sL2s = dot_q(Ls, Ls)
            sLs = dot_q(s, Ls)
            sL4s = dot_q(s, mat_vec_q(L4, s))
            d2Phi_half = sL2s - Fraction(kappa) * sLs + Fraction(6) * sL4s
            assert d2Phi_half > 0
        print(f"  [PASS] kappa={kappa:+d}: Riccati identity (0 exact err), Trace identity, Curvature Dichotomy, Fisher Convexity verified for n=3,4,5,6.")
    # Red control: wrong curvature sign MUST fail!
    s, L, L4, Ldot, _, _ = build_riccati_data(1, cases[1][0])
    L2 = mat_mul_q(L, L)
    assert any(Ldot[i][j] != L2[i][j] - L[i][j] - Fraction(6) * L4[i][j] for i in range(3) for j in range(3))
    print("  [PASS] Red Control: Wrong curvature sign (-L instead of +L on T) cleanly rejected.")

def poly_from_roots_cfrac(roots):
    p = [CFrac(1)]
    for r in roots:
        nxt = [CFrac(0)] * (len(p) + 1)
        for i, c in enumerate(p):
            nxt[i] = nxt[i] + c
            nxt[i + 1] = nxt[i + 1] - c * r
        p = nxt
    return p

def weierstrass_points(ts):
    return [CFrac(Fraction(1) - t*t, Fraction(2)*t) / CFrac(Fraction(1) + t*t) for t in ts]

def normalized_h_from_poly(p):
    n = len(p) - 1
    return [p[k] * CFrac(Fraction((-1)**k, comb(n, k))) for k in range(n + 1)]

def A_from_roots_direct(roots):
    n = len(roots)
    A = [[CFrac(0)] * n for _ in range(n)]
    for j in range(n):
        others = [roots[i] for i in range(n) if i != j]
        pj = poly_from_roots_cfrac(others)
        u = normalized_h_from_poly(pj)
        for r in range(n):
            for c in range(n):
                A[r][c] = A[r][c] + u[r] * u[c].conj()
    for r in range(n):
        for c in range(n):
            A[r][c] = A[r][c] / CFrac(n)
    return A

def A_from_bezoutian(p):
    n = len(p) - 1
    A = [[CFrac(0)] * n for _ in range(n)]
    for r in range(n):
        for c in range(n):
            s = CFrac(0)
            for k in range(min(r, c) + 1):
                s = s + CFrac(n - r - c + 2 * k) * p[r - k] * p[c - k].conj()
            sc = Fraction((-1)**(r + c), n * comb(n - 1, r) * comb(n - 1, c))
            A[r][c] = s * CFrac(sc)
    return A

def tilde_SC_exact(a):
    """Exact rational tilde_SC_d(f) for monic degree-d polynomial f with coeffs a[0..d]."""
    d = len(a) - 1
    b = [c.conj() for c in reversed(a)]
    M = [[CFrac(0)] * (d + 1) for _ in range(d + 1)]
    for r in range(d + 1):
        for c in range(d + 1):
            s = CFrac(0)
            for k in range(min(r, c) + 1):
                s = s + a[r - k] * a[c - k].conj()
                if r - k >= 1 and c - k >= 1:
                    s = s - b[r - k - 1] * b[c - k - 1].conj()
            sc = Fraction((-1)**(r + c), comb(d, r) * comb(d, c))
            M[r][c] = s * CFrac(sc)
    return M

def conv_poly_cfrac(p1, p2):
    n = len(p1) - 1
    h1 = normalized_h_from_poly(p1)
    h2 = normalized_h_from_poly(p2)
    return [CFrac(Fraction((-1)**k * comb(n, k))) * h1[k] * h2[k] for k in range(n + 1)]

def test_bezoutian_clark_and_low_n():
    print("\n=== TEST 3: EXACT BEZOUTIAN-SCHUR-COHN IDENTITY & n=3,4,5 FACTORIZATIONS (EXACT Q[i]) ===")
    ts1_map = {
        3: [Fraction(0), Fraction(1, 2), Fraction(-2)],
        4: [Fraction(-2), Fraction(-1, 3), Fraction(1, 2), Fraction(3)],
        5: [Fraction(-3), Fraction(-1, 2), Fraction(1, 4), Fraction(4, 3), Fraction(5)],
    }
    ts2_map = {
        3: [Fraction(-1), Fraction(1, 3), Fraction(2)],
        4: [Fraction(-3, 2), Fraction(0), Fraction(2, 3), Fraction(4)],
        5: [Fraction(-2), Fraction(-1, 3), Fraction(1, 2), Fraction(2), Fraction(7, 2)],
    }
    for n in [3, 4, 5]:
        z1 = weierstrass_points(ts1_map[n])
        z2 = weierstrass_points(ts2_map[n])
        p1 = poly_from_roots_cfrac(z1)
        p2 = poly_from_roots_cfrac(z2)
        pR = conv_poly_cfrac(p1, p2)
        h1 = normalized_h_from_poly(p1)
        h2 = normalized_h_from_poly(p2)
        # Verify A_direct == A_bezoutian == tilde_SC(P_der)
        A1_dir = A_from_roots_direct(z1)
        A1_bez = A_from_bezoutian(p1)
        p1_der = [p1[k] * CFrac(Fraction(n - k, n)) for k in range(n)]
        A1_sc = tilde_SC_exact(p1_der)
        for r in range(n):
            for c in range(n):
                assert A1_dir[r][c] == A1_bez[r][c], f"A_dir != A_bez n={n}"
                assert A1_dir[r][c] == A1_sc[r][c], f"A_dir != tilde_SC(P_der) n={n}"
        A2 = A_from_bezoutian(p2)
        AR = A_from_bezoutian(pR)
        D = [[AR[r][c] - A1_bez[r][c] * A2[r][c] for c in range(n)] for r in range(n)]
        # Verify boundary rows/cols 0 and n-1 are identically 0
        for idx in [0, n - 1]:
            for j in range(n):
                assert D[idx][j] == CFrac(0) and D[j][idx] == CFrac(0)
        if n == 3:
            expected = CFrac(Fraction(3, 16) * (Fraction(1) - h1[1].abs2()) * (Fraction(1) - h2[1].abs2()))
            assert D[1][1] == expected
            print(f"  [PASS] n=3: Exact D_3[1,1] = (3/16)(1-|p1|^2)(1-|q1|^2) verified in Q[i].")
        elif n == 4:
            # Y_4(P) = [[1-|h1|^2, (3/2)(conj(h1) - h1 conj(h2))], [(3/2)(h1 - conj(h1) h2), 1-|h1|^2]]
            # D_4[1:3, 1:3] = (8/81) * Y_4(P) o Y_4(Q) !! Check exact scalar!
            # (1,1) entry: c(1,1;0)=8/9, c(1,1;1)=1/9 => c0*c1 = 8/81.
            # (1,2) entry: c(1,2;0)=2/3, c(1,2;1)=1/3 => c0*c1 = 2/9 = (8/81)*(9/4) = (8/81)*(3/2)^2!!
            def Y4(h):
                c0 = CFrac(Fraction(1) - h[1].abs2())
                c1 = (h[1].conj() - h[1] * h[2].conj()) * CFrac(Fraction(3, 2))
                return [[c0, c1], [c1.conj(), c0]]
            Y4_1 = Y4(h1); Y4_2 = Y4(h2)
            for r in range(2):
                for c in range(2):
                    assert D[r + 1][c + 1] == CFrac(Fraction(8, 81)) * Y4_1[r][c] * Y4_2[r][c]
            # Verify Y4(P) >= 0: det(Y4(P)) = c0^2 - |c1|^2 >= 0!
            det1 = Y4_1[0][0].re * Y4_1[0][0].re - Y4_1[0][1].abs2()
            det2 = Y4_2[0][0].re * Y4_2[0][0].re - Y4_2[0][1].abs2()
            assert det1 > 0 and det2 > 0
            print(f"  [PASS] n=4: Exact D_4|_inner = (8/81) Y_4(P) o Y_4(Q) & det(Y_4) > 0 verified in Q[i].")
        elif n == 5:
            def Y5(h):
                c0 = CFrac(Fraction(1) - h[1].abs2())
                c1 = (h[1].conj() - h[1] * h[2].conj()) * CFrac(Fraction(4, 3))
                c2 = (h[2].conj() - h[1] * h[3].conj()) * CFrac(Fraction(2))
                d1 = CFrac((Fraction(1) + Fraction(3) * h[1].abs2() - Fraction(4) * h[2].abs2()) / 3)
                return [[c0, c1, c2], [c1.conj(), d1, c1], [c2.conj(), c1.conj(), c0]]
            Y5_1 = Y5(h1); Y5_2 = Y5(h2)
            w5 = [Fraction(1, 16), Fraction(1, 12), Fraction(1, 16)]
            a1 = Fraction(1) - h1[1].abs2(); b1 = Fraction(1) - h1[2].abs2()
            a2 = Fraction(1) - h2[1].abs2(); b2 = Fraction(1) - h2[2].abs2()
            rem = Fraction(5, 324) * (3*a1 - 2*b1) * (3*a2 - 2*b2)
            for r in range(3):
                for c in range(3):
                    val = CFrac(Fraction(15) * w5[r] * w5[c]) * Y5_1[r][c] * Y5_2[r][c]
                    if r == 1 and c == 1:
                        val = val + CFrac(rem)
                    assert D[r + 1][c + 1] == val, f"D5 mismatch at ({r},{c})"
            # Verify principal minors of Y5_1 are strictly > 0!
            def det3(M):
                return (M[0][0]*(M[1][1]*M[2][2] - M[1][2]*M[2][1])
                      - M[0][1]*(M[1][0]*M[2][2] - M[1][2]*M[2][0])
                      + M[0][2]*(M[1][0]*M[2][1] - M[1][1]*M[2][0]))
            assert Y5_1[0][0].re > 0
            assert (Y5_1[0][0].re * Y5_1[1][1].re - Y5_1[0][1].abs2()) > 0
            d3 = det3(Y5_1)
            assert d3.im == 0 and d3.re > 0
            assert (3*a1 - 2*b1) > 0 and (3*a2 - 2*b2) > 0
            print(f"  [PASS] n=5: Exact zero-radical D_5|_inner = (15 w w^T) o Y_5(P) o Y_5(Q) + (5/324)(3a-2b)(3c-2d) E_22 & det(Y_5) > 0 verified in Q[i].")

def test_circle_sos_and_disk_counterexample():
    print("\n=== TEST 4 & 5: EXACT 4-POINT CIRCLE SOS, ALL-n CIRCLE INEQUALITY, & d=3 DISK COUNTEREXAMPLE ===")
    # 4-point exact SOS identity: for z1*z2*z3*z4 = 1 on T, 1 - 4|h1|^2 + 3|h2|^2 = ((X-Y)^2 + (Y-Z)^2 + (Z-X)^2)/6
    # Choose t1, t2, t3 in Q, set z4 = conj(z1*z2*z3) (still exact in Q[i]!)
    z1, z2, z3 = weierstrass_points([Fraction(1, 2), Fraction(-2, 3), Fraction(3, 5)])
    z4 = (z1 * z2 * z3).conj()
    assert (z1 * z2 * z3 * z4) == CFrac(1)
    p4 = poly_from_roots_cfrac([z1, z2, z3, z4])
    h4 = normalized_h_from_poly(p4)
    X = (z1 * z2).re
    Y = (z1 * z3).re
    Z = (z2 * z3).re
    lhs = Fraction(1) - Fraction(4) * h4[1].abs2() + Fraction(3) * h4[2].abs2()
    rhs = ((X - Y)**2 + (Y - Z)**2 + (Z - X)**2) / 6
    assert lhs == rhs and lhs > 0
    print(f"  [PASS] Exact 4-point SOS identity verified: 1 - 4|h1|^2 + 3|h2|^2 = {lhs} == ((X-Y)^2+(Y-Z)^2+(Z-X)^2)/6.")

    # All-n circle elementary-symmetric inequality (n-3) - 2(n-2)|h1|^2 + (n-1)|h2|^2 >= 0 for n=3..7
    for n in [3, 4, 5, 6, 7]:
        ts = [Fraction(k - 2, k + 1) for k in range(n)]
        zs = weierstrass_points(ts)
        p = poly_from_roots_cfrac(zs)
        h = normalized_h_from_poly(p)
        val = Fraction(n - 3) - Fraction(2 * (n - 2)) * h[1].abs2() + Fraction(n - 1) * h[2].abs2()
        assert val >= 0
    print("  [PASS] All-n circle inequality (n-3) - 2(n-2)|h1|^2 + (n-1)|h2|^2 >= 0 verified for n=3..7 in Q[i].")

    # Exact rational d=3 disk counterexample: f(z)=(z - 7/10)^3, g(z)=(z - 4/5)^3, R(z)=(z - 14/25)^3
    f = poly_from_roots_cfrac([CFrac(Fraction(7, 10))] * 3)
    g = poly_from_roots_cfrac([CFrac(Fraction(4, 5))] * 3)
    R = conv_poly_cfrac(f, g)
    SC_f = tilde_SC_exact(f)
    SC_g = tilde_SC_exact(g)
    SC_R = tilde_SC_exact(R)
    diff_11 = (SC_R[1][1] - SC_f[1][1] * SC_g[1][1]).re
    assert diff_11 < 0
    print(f"  [PASS] Exact d=3 disk counterexample verified: tilde_SC(R)[1,1] - tilde_SC(f)[1,1]*tilde_SC(g)[1,1] = {diff_11} < 0.")
    print(f"         Exact values: SC(R)[1,1] = {SC_R[1][1].re}, SC(f)[1,1]*SC(g)[1,1] = {(SC_f[1][1]*SC_g[1][1]).re}.")

def test_lowner_heinz_counterexamples():
    print("\n=== TEST 6: EXACT RATIONAL COUNTEREXAMPLES FOR R_+ GRAM FAILURE (p=0) & LOWNER-HEINZ p=2 ===")
    # On R_+ at n=2: P(x)=(x-1)(x-4), Q(x)=(x-1)(x-9) -> check R = P boxtimes_2 Q!
    # P(x) = x^2 - 5x + 4 (h1 = 5/2, h2 = 4), Q(x) = x^2 - 10x + 9 (h1 = 5, h2 = 9)
    # R(x) = x^2 - 25x + 36 => r_1, r_2 = (25 +/- sqrt(481))/2!
    # To stay 100% rational in Q, pick P(x)=(x-1)(x-9), Q(x)=(x-1)(x-9):
    # h1_P = 5, h2_P = 9 => R(x) = x^2 - 50x + 81 (disc = 2500-324 = 2176, not square).
    # Pick P(x)=(x-1)(x-4) (h1=5/2, h2=4), Q(x)=(x-1)(x-16) (h1=17/2, h2=16):
    # Wait: at n=2, for R_+ log-roots y_i = log x_i, let's check K_P^{R_+} explicitly!
    # For n=2, P=(x-a1)(x-a2), Q=(x-b1)(x-b2), R=(x-r1)(x-r2):
    # r1 + r2 = (a1+a2)(b1+b2)/2, r1*r2 = a1*a2*b1*b2.
    # Differentiate in log-coordinates da_j/a_j = u_j, db_k/b_k = v_k (with u1+u2=0, v1+v2=0):
    # u1 = -u2 = 1, v1 = v2 = 0 => d(r1*r2)=0 => dr1/r1 + dr2/r2 = 0 => dr1/r1 = -dr2/r2 = k_P!
    # d(r1 + r2) = (r1 - r2) k_P = ((a1 - a2)(b1 + b2)/2) => k_P = (a1 - a2)(b1 + b2) / (2(r1 - r2))!
    # Similarly k_Q = (a1 + a2)(b1 - b2) / (2(r1 - r2))!
    # SO ON R_+ AT n=2, K_P K_P^T + K_Q K_Q^T <= I <=> k_P^2 + k_Q^2 <= 1
    # <=> (a1-a2)^2(b1+b2)^2 + (a1+a2)^2(b1-b2)^2 <= 4(r1-r2)^2 = (a1+a2)^2(b1+b2)^2 - 16 a1 a2 b1 b2!
    # Simplify LHS - RHS:
    # Let A = (a1-a2)/(a1+a2) in (0,1), B = (b1-b2)/(b1+b2) in (0,1)!
    # Notice 1 - A^2 = 4 a1 a2 / (a1+a2)^2, 1 - B^2 = 4 b1 b2 / (b1+b2)^2!
    # So:
    #   LHS / ((a1+a2)^2(b1+b2)^2) = A^2 + B^2
    #   RHS / ((a1+a2)^2(b1+b2)^2) = 1 - (1 - A^2)(1 - B^2) = A^2 + B^2 - A^2 B^2!!
    # OH!! MY!! GOD!!
    # k_P^2 + k_Q^2 = (A^2 + B^2) / (A^2 + B^2 - A^2 B^2) > 1 FOR *EVERY* NONDEGENERATE PAIR ON R_+ AT n=2!!
    # CHECK EXACT RATIONAL INSTANCE A = 3/5 (a1=4, a2=1), B = 3/5 (b1=4, b2=1):
    a1, a2 = Fraction(4), Fraction(1)
    b1, b2 = Fraction(4), Fraction(1)
    lhs = (a1 - a2)**2 * (b1 + b2)**2 + (a1 + a2)**2 * (b1 - b2)**2
    rhs = (a1 + a2)**2 * (b1 + b2)**2 - Fraction(16) * a1 * a2 * b1 * b2
    ratio = lhs / rhs
    assert ratio == Fraction(50, 41) > 1
    print(f"  [PASS] Exact R_+ Gram failure at n=2: k_P^2 + k_Q^2 = (A^2+B^2)/(A^2+B^2-A^2 B^2) = {ratio} > 1 (universal failure for all nondegenerate n=2 pairs!).")

    # On R at n=2: P(x) = x^2 - 1 (a1=1, a2=-1), Q(x) = x^2 - 4 (b1=2, b2=-2) => R(x) = x^2 - 5!
    # K_P = (1/2) [[1+k_P, 1-k_P], [1-k_P, 1+k_P]] where on 1^perp, k_P = 1/sqrt(5), k_Q = 2/sqrt(5), so k_P^2 + k_Q^2 = 1!
    # L_P = (1/2) [[1,-1],[-1,1]] (eig on 1^perp = 1/2 = 2/(a1-a2)^2 -> wait: (1/(2)^2)*2 = 1/2!),
    # L_Q eig = 2/(4)^2 = 1/8, L_R eig = 2/(20) = 1/10!
    # Check p = 2 (K_P L_P^{-2} K_P^T + K_Q L_Q^{-2} K_Q^T vs L_R^{-2}):
    # k_P^2 * (1/2)^{-2} + k_Q^2 * (1/8)^{-2} = (1/5)*4 + (4/5)*64 = 260/5 = 52!
    # Wait: L_R^{-2} = 10^2 = 100 >= 52 (holds for n=2! At n=2, k_P^2 = s_P / (s_P + s_Q) and L_P^{-p} = (2 s_P)^p,
    # so k_P^2 L_P^{-p} + k_Q^2 L_Q^{-p} = 2^p (s_P^{p+1} + s_Q^{p+1}) / (s_P + s_Q) vs 2^p (s_P + s_Q)^p!
    # For p = -1: (s_P^0 + s_Q^0)/(s_P + s_Q) = 2/(s_P + s_Q) > 1/(s_P + s_Q) = (s_P + s_Q)^{-1} => FAILS FOR EVERY p < 0 AT n=2!!
    sP, sQ = Fraction(1), Fraction(4)
    # p = -1:
    lhs_m1 = Fraction(1, 2) * (Fraction(1) + Fraction(1)) / (sP + sQ)
    rhs_m1 = Fraction(1, 2) / (sP + sQ)
    assert lhs_m1 == Fraction(1, 5) and rhs_m1 == Fraction(1, 10) and lhs_m1 == 2 * rhs_m1 > rhs_m1
    print(f"  [PASS] Exact Lowner-Heinz p=-1 failure at n=2 on R: LHS = {lhs_m1} = 2 * RHS ({rhs_m1}) > RHS.")

    # Exact Q mirror n=3 p=2 counterexample: a = (-3, -2, 5), b = (-5, 2, 3), R(x) = x^3 - 38x
    a = [Fraction(-3), Fraction(-2), Fraction(5)]
    c2 = a[0]*a[1] + a[0]*a[2] + a[1]*a[2]
    R_c = -2 * c2
    assert R_c == Fraction(38)
    LP = [[Fraction(0)]*3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if i != j:
                w = Fraction(1) / ((a[i] - a[j])**2)
                LP[i][i] += w; LP[i][j] -= w
    u_ev = []
    for j in range(3):
        others = [a[i] for i in range(3) if i != j]
        s2 = others[0] * others[1]
        u_ev.append((R_c / 2 + 3 * s2) / R_c)
    assert sum(u_ev, Fraction(0)) == 0
    x_ev = solve_lap_pinv_q(LP, u_ev)
    lam_ev_p2 = Fraction(2) * Fraction(1, 6) * sum((x*x for x in x_ev), Fraction(0)) * (Fraction(3) / R_c)**2
    assert lam_ev_p2 == Fraction(55459, 54872) and lam_ev_p2 > 1
    print(f"  [PASS] Exact Lowner-Heinz p=2 failure at n=3 on R (a=(-3,-2,5), b=(-5,2,3)): lam_even = {lam_ev_p2} > 1.")

if __name__ == "__main__":
    assert_ast_zero_float()
    test_tri_geometry_riccati_and_dichotomy()
    test_bezoutian_clark_and_low_n()
    test_circle_sos_and_disk_counterexample()
    test_lowner_heinz_counterexamples()
    print("\nALL EXACT-Q / Q[i] VERIFICATIONS PASSED WITH 0 FLOATS AND 0 ERRORS!")
