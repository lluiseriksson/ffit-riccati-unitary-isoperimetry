import os
import numpy as np
from math import comb, factorial
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
})

outdir = "/srv/work/lenovo-dell/hilo1-cycle38-ffit/release/paper/figs"
os.makedirs(outdir, exist_ok=True)
rng = np.random.default_rng(2026)

# ------------------------------------------------------------------
# FIGURE 1: Tri-Geometry Curvature Dichotomy & Compact Unitary Isoperimetry
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

ns = [3, 4, 5, 6]
T_vals, R_vals, H_vals = [], [], []
for n in ns:
    t_list, h_list = [], []
    for _ in range(150):
        th = np.sort(rng.uniform(0, 2*np.pi, n))
        s = np.array([0.5*sum(1.0/np.tan((th[i]-th[j])/2.0) for j in range(n) if j!=i) for i in range(n)])
        L = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    w = 0.25 / (np.sin((th[i]-th[j])/2.0)**2)
                    L[i, i] += w; L[i, j] -= w
        t_list.append(float(s @ np.linalg.pinv(L) @ s) / (n*(n-1)/2.0))
        y = np.sort(rng.uniform(-2.2, 2.2, n))
        sh = np.array([0.5*sum(1.0/np.tanh((y[i]-y[j])/2.0) for j in range(n) if j!=i) for i in range(n)])
        Lh = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    w = 0.25 / (np.sinh((y[i]-y[j])/2.0)**2)
                    Lh[i, i] += w; Lh[i, j] -= w
        h_list.append(float(sh @ np.linalg.pinv(Lh) @ sh) / (n*(n-1)/2.0))
    T_vals.append((min(t_list), np.median(t_list), max(t_list)))
    R_vals.append(1.0)
    H_vals.append((min(h_list), np.median(h_list), max(h_list)))

x = np.array(ns)
ax1.axhline(1.0, color="#1f77b4", lw=1.6, ls="--", label=r"$\mathbb{R}\;(\kappa=0)$: exact $= 1$")
ax1.fill_between(x, [v[0] for v in T_vals], [v[2] for v in T_vals], color="#2ca02c", alpha=0.22)
ax1.plot(x, [v[1] for v in T_vals], "o-", color="#2ca02c", lw=1.6, ms=5, label=r"$\mathbb{T}\;(\kappa=+1)$: strictly $\leq 1$")
ax1.fill_between(x, [v[0] for v in H_vals], [min(v[2], 3.5) for v in H_vals], color="#d62728", alpha=0.18)
ax1.plot(x, [v[1] for v in H_vals], "s-", color="#d62728", lw=1.6, ms=5, label=r"$\mathbb{R}_+\;(\kappa=-1)$: strictly $> 1$")
ax1.set_xticks(ns)
ax1.set_ylim(0, 3.6)
ax1.set_xlabel(r"Degree $n$")
ax1.set_ylabel(r"Normalized $\langle s_P^{(\kappa)}, (L_P^{(\kappa)})^+ s_P^{(\kappa)} \rangle / \binom{n}{2}$")
ax1.set_title(r"(a) Tri-Geometry Curvature Dichotomy")
ax1.grid(True)
ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

ns_iso = np.array([2, 3, 4, 5, 6])
proved_lb = ns_iso**2 * (ns_iso - 1) / 8.0
haar_val = ns_iso * (ns_iso - 1)**2 / 4.0
emp_inf = np.array([0.5000, 2.3811, 6.5473, 13.9045, 25.3748])
ax2.plot(ns_iso, haar_val, "^--", color="#555555", lw=1.4, ms=5, label=r"Haar limit $\frac{n(n-1)^2}{4}$")
ax2.plot(ns_iso, emp_inf, "o-", color="#1f77b4", lw=1.7, ms=5.5, label=r"Empirical $\inf_{P \in \mathcal{P}_n(\mathbb{T})} M_n^{\mathbb{T}}(P)$")
ax2.plot(ns_iso, proved_lb, "s-", color="#2ca02c", lw=1.7, ms=5.5, label=r"Proved bound $\frac{n^2(n-1)}{8}$ (exact at $n=2$)")
ax2.fill_between(ns_iso, proved_lb, emp_inf, color="#2ca02c", alpha=0.14)
ax2.set_xticks(ns_iso)
ax2.set_xlabel(r"Degree $n$")
ax2.set_ylabel(r"$M_n^{\mathbb{T}}(P) = \frac{E_n^{\mathbb{T}}(P)}{1 - E_n^{\mathbb{T}}(P)}\,\Phi_n^{\mathbb{T}}(P)$")
ax2.set_title(r"(b) All-$n$ Compact Unitary Isoperimetric Inequality")
ax2.grid(True)
ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(outdir, "fig1_riccati_isoperimetry.pdf"))
plt.close(fig)

# ------------------------------------------------------------------
# FIGURE 2: Lowner-Heinz Power Dichotomy & Exponential Unitary Heat-Stam
# ------------------------------------------------------------------
def add_conv(p1, p2):
    m = len(p1) - 1
    res = np.zeros(m + 1)
    for k in range(m + 1):
        s = 0.0
        for i in range(k + 1):
            j = k - i
            s += (factorial(m-i)*factorial(m-j)/(factorial(m)*factorial(m-k))) * p1[i] * p2[j]
        res[k] = s
    return res

def mult_conv(p1, p2):
    n = len(p1) - 1
    h1 = np.array([((-1)**k)*p1[k]/comb(n,k) for k in range(n+1)], dtype=complex)
    h2 = np.array([((-1)**k)*p2[k]/comb(n,k) for k in range(n+1)], dtype=complex)
    return np.array([((-1)**k)*comb(n,k)*h1[k]*h2[k] for k in range(n+1)], dtype=complex)

def lap_R(x):
    n = len(x); L = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                w = 1.0/(x[i]-x[j])**2
                L[i,i] += w; L[i,j] -= w
    return L

def lap_T(th):
    n = len(th); L = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                w = 0.25/(np.sin((th[i]-th[j])/2.0)**2)
                L[i,i] += w; L[i,j] -= w
    return L

def lap_H(y):
    n = len(y); L = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                w = 0.25/(np.sinh((y[i]-y[j])/2.0)**2)
                L[i,i] += w; L[i,j] -= w
    return L

def mat_pow_perp(L, p):
    w, v = np.linalg.eigh(L)
    out = np.zeros_like(L)
    for k in range(len(w)):
        if w[k] > 1e-11:
            out += (w[k]**p) * np.outer(v[:, k], v[:, k])
    return out

def jac_R(a, b):
    n = len(a)
    r0 = np.sort(np.roots(add_conv(np.poly(a), np.poly(b))).real)
    KP = np.zeros((n, n)); KQ = np.zeros((n, n))
    eps = 1e-6
    for j in range(n):
        ap = a.copy(); ap[j] += eps; am = a.copy(); am[j] -= eps
        KP[:, j] = (np.sort(np.roots(add_conv(np.poly(ap), np.poly(b))).real) - np.sort(np.roots(add_conv(np.poly(am), np.poly(b))).real)) / (2*eps)
        bp = b.copy(); bp[j] += eps; bm = b.copy(); bm[j] -= eps
        KQ[:, j] = (np.sort(np.roots(add_conv(np.poly(a), np.poly(bp))).real) - np.sort(np.roots(add_conv(np.poly(a), np.poly(bm))).real)) / (2*eps)
    return r0, KP, KQ

def jac_H(y1, y2):
    n = len(y1)
    def get_y(u, v):
        r = np.sort(np.roots(mult_conv(np.poly(np.exp(u)), np.poly(np.exp(v)))).real)
        return np.log(r)
    r0 = get_y(y1, y2)
    KP = np.zeros((n, n)); KQ = np.zeros((n, n))
    eps = 1e-6
    for j in range(n):
        u1 = y1.copy(); u1[j] += eps; u2 = y1.copy(); u2[j] -= eps
        KP[:, j] = (get_y(u1, y2) - get_y(u2, y2)) / (2*eps)
        v1 = y2.copy(); v1[j] += eps; v2 = y2.copy(); v2[j] -= eps
        KQ[:, j] = (get_y(y1, v1) - get_y(y1, v2)) / (2*eps)
    return r0, KP, KQ

ps = np.linspace(-0.3, 2.2, 55)
a3 = np.array([-4.0, -3.0, 7.0]); b3 = np.array([-7.0, 3.0, 4.0])
r3, KP_R, KQ_R = jac_R(a3, b3)
LP_R, LQ_R, LR_R = lap_R(a3), lap_R(b3), lap_R(r3)
lam_R = []
for p in ps:
    M = mat_pow_perp(LR_R, p/2.0) @ (KP_R @ mat_pow_perp(LP_R, -p) @ KP_R.T + KQ_R @ mat_pow_perp(LQ_R, -p) @ KQ_R.T) @ mat_pow_perp(LR_R, p/2.0)
    lam_R.append(np.linalg.eigvalsh(M).max())

y1 = np.array([-1.2, 0.0, 1.5]); y2 = np.array([-0.8, 0.2, 1.1])
yr, KP_H, KQ_H = jac_H(y1, y2)
LP_H, LQ_H, LR_H = lap_H(y1), lap_H(y2), lap_H(yr)
lam_H = []
for p in ps:
    M = mat_pow_perp(LR_H, p/2.0) @ (KP_H @ mat_pow_perp(LP_H, -p) @ KP_H.T + KQ_H @ mat_pow_perp(LQ_H, -p) @ KQ_H.T) @ mat_pow_perp(LR_H, p/2.0)
    lam_H.append(np.linalg.eigvalsh(M).max())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
ax1.axvspan(0.0, 1.0, color="#2ca02c", alpha=0.12, label=r"Contraction window $p \in [0, 1]$")
ax1.axhline(1.0, color="black", lw=1.0, ls=":")
ax1.plot(ps, lam_R, "-", color="#1f77b4", lw=1.8, label=r"$\mathbb{R}$ mirror $a=(-4,-3,7)$: fails $p<0$ and $p>1.84$")
ax1.plot(ps, lam_H, "--", color="#d62728", lw=1.8, label=r"$\mathbb{R}_+$ ($n=3$): fails at $p=0$, holds at $p=1$")
ax1.set_ylim(0.50, 1.45)
ax1.set_xlabel(r"Exponent $p$")
ax1.set_ylabel(r"$\lambda_{\max}(L_R^{p/2}(K_P L_P^{-p} K_P^\top + K_Q L_Q^{-p} K_Q^\top)L_R^{p/2})$")
ax1.set_title(r"(a) Sharp Löwner--Heinz Power Dichotomy")
ax1.grid(True)
ax1.legend(loc="upper center", frameon=True, framealpha=0.92)

ts = np.linspace(0.0, 1.0, 40)
cols = {2: "#2ca02c", 3: "#1f77b4", 4: "#d62728"}
for n in [2, 3, 4]:
    th0 = np.linspace(0.0, 1.2, n)
    p0 = np.poly(np.exp(1j * th0))
    h0 = np.array([((-1)**k)*p0[k]/comb(n,k) for k in range(n+1)], dtype=complex)
    s0 = np.array([0.5*sum(1.0/np.tan((th0[i]-th0[j])/2.0) for j in range(n) if j!=i) for i in range(n)])
    Phi0 = float(s0 @ s0)
    exact_inv, bound_inv = [], []
    for t in ts:
        ht = np.array([h0[k]*np.exp(-t*k*(n-k)/2.0) for k in range(n+1)])
        rt = np.roots(np.array([((-1)**k)*comb(n,k)*ht[k] for k in range(n+1)]))
        tht = np.angle(rt)
        st = np.array([0.5*sum(1.0/np.tan((tht[i]-tht[j])/2.0) for j in range(n) if j!=i) for i in range(n)])
        exact_inv.append(1.0 / float(st @ st))
        bound_inv.append(np.exp(0.5*n*t)/Phi0 + (8.0/(n*n*(n-1)))*(np.exp(0.5*n*t)-1.0))
    ax2.plot(ts, exact_inv, "-", color=cols[n], lw=1.7, label=rf"$n={n}$ exact $\Phi_n^{{\mathbb{{T}}}}(P_t)^{{-1}}$")
    ax2.plot(ts, bound_inv, "--", color=cols[n], lw=1.2, alpha=0.85, label=rf"$n={n}$ Grönwall bound")

ax2.set_yscale("log")
ax2.set_xlabel(r"Unitary heat time $t$")
ax2.set_ylabel(r"$\Phi_n^{\mathbb{T}}(P \boxtimes_n^{\mathbb{T}} U_n^{(t)})^{-1}$")
ax2.set_title(r"(b) Exponential Unitary Heat-Stam (Exact at $n=2$)")
ax2.grid(True, which="both")
ax2.legend(loc="lower right", ncol=2, fontsize=7.0, frameon=True, framealpha=0.92)

fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(outdir, "fig2_lowner_heinz_dichotomy.pdf"))
plt.close(fig)

# ------------------------------------------------------------------
# FIGURE 3: Disk Counterexample vs Unitary D_n >= 0 & Trilinear Tensor C
# ------------------------------------------------------------------
def schur_cohn_tilde_11(r):
    return r**2 + (1.0 - r**6) / 9.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

r_grid = np.linspace(0.0, 1.0, 200)
# Plot SC_3((z - r*0.8)^3)_{1,1} - SC_3((z - r)^3)_{1,1} * SC_3((z - 0.8)^3)_{1,1}
r2_fix = 0.8
diff_disk = [schur_cohn_tilde_11(r1 * r2_fix) - schur_cohn_tilde_11(r1) * schur_cohn_tilde_11(r2_fix) for r1 in r_grid]
# Compare with unitary P in P_4(T) where |h3|=|h1|: D_4[1,1] = (8/81)(1 - r1^2)(1 - r2^2)
diff_unit = [(8.0/81.0) * (1.0 - r1**2) * (1.0 - r2_fix**2) for r1 in r_grid]

ax1.axhline(0.0, color="black", lw=0.9, ls=":")
ax1.plot(r_grid, diff_unit, "-", color="#2ca02c", lw=1.8, label=r"Unitary $P,Q \in \mathcal{P}_4(\mathbb{T})$: $\frac{8}{81}(1-|\hat{p}_1|^2)(1-|\hat{q}_1|^2) \geq 0$")
ax1.plot(r_grid, diff_disk, "-", color="#d62728", lw=1.8, label=r"Disk $f=(z-r)^3,\; g=(z-\frac{4}{5})^3$: violates $< 0$")
ax1.plot([0.7], [schur_cohn_tilde_11(0.56) - schur_cohn_tilde_11(0.7)*schur_cohn_tilde_11(0.8)], "ko", ms=5.5,
         label=r"Exact $\mathbb{Q}$ witness $r=\frac{7}{10}$ ($-\frac{10220043}{3125000000}$)")
ax1.fill_between(r_grid, diff_disk, 0, where=(np.array(diff_disk) < 0), color="#d62728", alpha=0.16)
ax1.set_xlabel(r"Parameter $r = |\hat{f}_1|$ (with $|\hat{g}_1| = 4/5$)")
ax1.set_ylabel(r"$(1,1)$ diagonal gap $\widetilde{\mathrm{SC}}_3(R)_{1,1} - \widetilde{\mathrm{SC}}_3(f)_{1,1}\widetilde{\mathrm{SC}}_3(g)_{1,1}$")
ax1.set_title(r"(a) Exact $d=3$ Disk Obstruction vs. Unitary Self-Reciprocity")
ax1.grid(True)
ax1.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92)

# Right panel: Singular values of C / sqrt(n) for n=5 across R, T, R_+
n = 5
# R
a5 = np.array([-2.3, -0.9, 0.1, 1.2, 1.9]); b5 = np.array([-1.7, -0.5, 0.2, 0.8, 1.2])
pR5 = add_conv(np.poly(a5), np.poly(b5))
r5 = np.sort(np.roots(pR5).real); Rpr5 = np.polyval(np.polyder(pR5), r5)
CR = np.zeros((n, n*n))
for j in range(n):
    sj = np.poly(np.delete(a5, j))
    for k in range(n):
        sk = np.poly(np.delete(b5, k))
        CR[:, j*n + k] = np.polyval(add_conv(sj, sk), r5) / Rpr5
sv_R = np.linalg.svd(CR, compute_uv=False) / np.sqrt(n)

# T
th1 = np.array([0.0, 0.7, 1.9, 3.2, 5.1]); th2 = np.array([0.3, 1.2, 2.4, 4.1, 5.5])
z1 = np.exp(1j*th1); z2 = np.exp(1j*th2)
pRT = mult_conv(np.poly(z1), np.poly(z2))
rT = np.roots(pRT); RprT = np.polyval(np.polyder(pRT), rT)
CT = np.zeros((n, n*n), dtype=complex)
for j in range(n):
    sj = np.poly(np.delete(z1, j))
    for k in range(n):
        sk = np.poly(np.delete(z2, k))
        CT[:, j*n + k] = np.polyval(mult_conv(sj, sk), rT) / RprT
sv_T = np.linalg.svd(CT, compute_uv=False) / np.sqrt(n)

# R_+
u5 = np.array([0.3, 0.9, 1.6, 2.8, 4.5]); v5 = np.array([0.4, 1.1, 2.0, 3.1, 5.0])
pRH = mult_conv(np.poly(u5), np.poly(v5))
rH = np.sort(np.roots(pRH).real); RprH = np.polyval(np.polyder(pRH), rH)
CH = np.zeros((n, n*n))
for j in range(n):
    sj = np.poly(np.delete(u5, j))
    for k in range(n):
        sk = np.poly(np.delete(v5, k))
        CH[:, j*n + k] = np.polyval(mult_conv(sj, sk), rH).real / RprH.real
sv_H = np.linalg.svd(CH, compute_uv=False) / np.sqrt(n)

idx = np.arange(1, n + 1)
ax2.axhline(1.0, color="black", lw=1.0, ls="--", label=r"Contraction threshold $\sigma_k / \sqrt{n} = 1$")
ax2.plot(idx, sv_R, "o-", color="#1f77b4", lw=1.7, ms=5.5, label=r"$\mathbb{R}$ ($n=5$): exact $\sigma_1=\sigma_2=\sqrt{n}$, $\sigma_{3..5} < \sqrt{n}$")
ax2.plot(idx, sv_T, "s-", color="#2ca02c", lw=1.7, ms=5.5, label=r"$\mathbb{T}$ ($n=5$): exact $\sigma_1=\sigma_2=\sqrt{n}$, $\sigma_{3..5} < \sqrt{n}$")
ax2.plot(idx, sv_H, "^-", color="#d62728", lw=1.7, ms=5.5, label=r"$\mathbb{R}_+$ ($n=5$): exceeds $\sqrt{n}$ ($\sigma_1/\sqrt{n} > 1$)")
ax2.set_xticks(idx)
ax2.set_xlabel(r"Singular value index $k$")
ax2.set_ylabel(r"Normalized singular value $\sigma_k(C) / \sqrt{n}$")
ax2.set_title(r"(b) Trilinear Coupling Tensor Spectrum ($n=5$)")
ax2.grid(True)
ax2.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)

fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(outdir, "fig3_bezoutian_disk_obstruction.pdf"))
plt.close(fig)
print("Generated all 3 vector PDF STIX figures successfully.")
