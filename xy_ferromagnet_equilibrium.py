"""
==============================================================================
  Equilibrium Response of Anisotropic XY Ferromagnet — Monte Carlo Simulation
  ----------------------------------------------------------------------------
  Based on:
    • Berezinskii (1971), JETP 32, 493
    • Kosterlitz & Thouless (1973), J. Phys. C 6, 1181
    • José, Kadanoff, Kirkpatrick & Nelson, PRB 16, 1217 (1977)
    • Gupta & Baillie, PRB 45, 2883 (1992) — vortex / BKT analysis
    • Peczak & Landau, PRB 39, 11412 (1989) — finite-size scaling
  Hamiltonian:
    H = -J Σ_{<ij>} (Sx_i Sx_j + A Sy_i Sy_j)
    where A = 1  → isotropic XY
          A = 0  → Ising (Sx only)
          0 < A < 1 → anisotropic XY
==============================================================================
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import os
import sys
import time
import datetime
import warnings
warnings.filterwarnings("ignore")

# ── Resource detection ────────────────────────────────────────────────────────
def detect_compute_resources():
    info = {"cuda": False, "cuda_device": None, "n_cpu": 1, "backend": "numpy"}
    try:
        import multiprocessing
        info["n_cpu"] = multiprocessing.cpu_count()
    except Exception:
        pass
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
        info["cuda"] = True
        dev = cp.cuda.Device(0)
        info["cuda_device"] = dev.attributes
        info["backend"] = "cupy"
    except Exception:
        pass
    try:
        import numba
        info["numba"] = True
    except Exception:
        info["numba"] = False
    return info

RESOURCES = detect_compute_resources()

# ── Numpy / CuPy backend ──────────────────────────────────────────────────────
if RESOURCES["cuda"]:
    import cupy as xp
    _np = __import__("numpy")
else:
    import numpy as xp
    _np = xp

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.gridspec as gridspec
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter


# ══════════════════════════════════════════════════════════════════════════════
#  CIF PARSER
# ══════════════════════════════════════════════════════════════════════════════
def parse_cif(filepath):
    """Extract crystal information from a CIF file."""
    data = {
        "formula": "Unknown",
        "space_group": "Unknown",
        "a": 0.0, "b": 0.0, "c": 0.0,
        "alpha": 90.0, "beta": 90.0, "gamma": 90.0,
        "volume": 0.0,
        "atoms": [],
        "atom_types": {},
        "J_estimate": 1.0,
        "lattice_type": "cubic",
        "dimension": 2
    }
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()

        in_atom_loop = False
        atom_labels = []

        for line in lines:
            s = line.strip()
            if "_chemical_formula_sum" in s:
                try:
                    data["formula"] = s.split()[-1].strip("'\"")
                except Exception:
                    pass
            if "_symmetry_space_group_name_H-M" in s:
                try:
                    data["space_group"] = s.split(None, 1)[1].strip().strip("'\"")
                except Exception:
                    pass
            if s.startswith("_cell_length_a"):
                try:
                    data["a"] = float(s.split()[-1].replace("(", "").replace(")", ""))
                except Exception:
                    pass
            elif s.startswith("_cell_length_b"):
                try:
                    data["b"] = float(s.split()[-1].replace("(", "").replace(")", ""))
                except Exception:
                    pass
            elif s.startswith("_cell_length_c"):
                try:
                    data["c"] = float(s.split()[-1].replace("(", "").replace(")", ""))
                except Exception:
                    pass
            elif s.startswith("_cell_angle_alpha"):
                try:
                    data["alpha"] = float(s.split()[-1].replace("(", "").replace(")", ""))
                except Exception:
                    pass
            elif s.startswith("_cell_angle_beta"):
                try:
                    data["beta"] = float(s.split()[-1].replace("(", "").replace(")", ""))
                except Exception:
                    pass
            elif s.startswith("_cell_angle_gamma"):
                try:
                    data["gamma"] = float(s.split()[-1].replace("(", "").replace(")", ""))
                except Exception:
                    pass
            elif s.startswith("_cell_volume"):
                try:
                    data["volume"] = float(s.split()[-1].replace("(", "").replace(")", ""))
                except Exception:
                    pass
            if "loop_" in s:
                in_atom_loop = False
                atom_labels = []
            elif s.startswith("_atom_site_"):
                in_atom_loop = True
                atom_labels.append(s.replace("_atom_site_", ""))
            elif in_atom_loop and s and not s.startswith("_") and not s.startswith("#"):
                parts = line.split()
                if len(parts) >= len(atom_labels) and atom_labels:
                    atom_info = dict(zip(atom_labels, parts))
                    data["atoms"].append(atom_info)
                    sym = atom_info.get("type_symbol", atom_info.get("label", "?"))
                    sym = "".join(c for c in sym if c.isalpha())
                    if sym:
                        data["atom_types"][sym] = data["atom_types"].get(sym, 0) + 1

        # Determine lattice type from angles
        a_eq_b = abs(data["a"] - data["b"]) < 0.01
        b_eq_c = abs(data["b"] - data["c"]) < 0.01
        right_angles = (abs(data["alpha"] - 90) < 0.5 and
                        abs(data["beta"] - 90) < 0.5 and
                        abs(data["gamma"] - 90) < 0.5)
        if a_eq_b and b_eq_c and right_angles:
            data["lattice_type"] = "cubic"
        elif right_angles:
            data["lattice_type"] = "orthorhombic"
        else:
            data["lattice_type"] = "general"

        # Estimate exchange coupling J from lattice parameter (heuristic)
        # Typical LAMOX compounds: J ~ 1.0 meV; scaled by lattice compression
        if data["a"] > 0:
            data["J_estimate"] = round(7.2 / data["a"], 4)

    except Exception as e:
        data["error"] = str(e)
    return data


# ══════════════════════════════════════════════════════════════════════════════
#  MONTE CARLO CORE  (vectorised, CPU or GPU)
# ══════════════════════════════════════════════════════════════════════════════
class XYFerromagnetMC:
    """
    Anisotropic XY Ferromagnet on a square (2-D) or simple-cubic (3-D) lattice.
    H = -J Σ_{<ij>} (Sx_i Sx_j + A Sy_i Sy_j)
    Spins are unit vectors in the xy-plane: S = (cos θ, sin θ).
    """

    def __init__(self, Lx, Ly, Lz=1, J=1.0, A=1.0, T=1.0,
                 use_parallel=True, n_cpu=1):
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz
        self.N  = Lx * Ly * Lz
        self.J  = J
        self.A  = A
        self.T  = T
        self.beta = 1.0 / T if T > 1e-10 else 1e10
        self.n_cpu = max(1, n_cpu)
        self.dim = 3 if Lz > 1 else 2

        # Initialise random spin angles [0, 2π)
        self.theta = np.random.uniform(0, 2 * np.pi, (Lz, Ly, Lx))

    # ── Energy ────────────────────────────────────────────────────────────────
    def _total_energy(self):
        th = self.theta
        J, A = self.J, self.A
        # x-direction neighbours
        dx = np.roll(th, -1, axis=2)
        # y-direction neighbours
        dy = np.roll(th, -1, axis=1)
        E = -J * (np.cos(th) * np.cos(dx) + A * np.sin(th) * np.sin(dx))
        E += -J * (np.cos(th) * np.cos(dy) + A * np.sin(th) * np.sin(dy))
        if self.dim == 3:
            dz = np.roll(th, -1, axis=0)
            E += -J * (np.cos(th) * np.cos(dz) + A * np.sin(th) * np.sin(dz))
        return float(np.sum(E))

    # ── Metropolis sweep (checkerboard) ───────────────────────────────────────
    def _metropolis_sweep(self, delta=0.5):
        J, A, beta = self.J, self.A, self.beta
        Lz, Ly, Lx = self.Lz, self.Ly, self.Lx
        th = self.theta
        accepted = 0
        total = 0

        # Vectorised checkerboard update
        for parity in (0, 1):
            # Build checkerboard mask
            iz, iy, ix = np.meshgrid(
                np.arange(Lz), np.arange(Ly), np.arange(Lx), indexing="ij"
            )
            mask = ((ix + iy + iz) % 2) == parity
            idx = np.where(mask)

            n_sites = len(idx[0])
            # Propose new angles
            dth = np.random.uniform(-delta * np.pi, delta * np.pi, n_sites)
            th_new = th[idx] + dth

            # Compute dE for each site
            cos_old = np.cos(th[idx])
            sin_old = np.sin(th[idx])
            cos_new = np.cos(th_new)
            sin_new = np.sin(th_new)

            dE = np.zeros(n_sites)
            for shift, ax in [(-1, 2), (1, 2), (-1, 1), (1, 1)]:
                th_nb = np.roll(th, shift, axis=ax)[idx]
                c_nb  = np.cos(th_nb)
                s_nb  = np.sin(th_nb)
                dE += -J * ((cos_new - cos_old) * c_nb +
                             A * (sin_new - sin_old) * s_nb)
            if self.dim == 3:
                for shift in (-1, 1):
                    th_nb = np.roll(th, shift, axis=0)[idx]
                    c_nb  = np.cos(th_nb)
                    s_nb  = np.sin(th_nb)
                    dE += -J * ((cos_new - cos_old) * c_nb +
                                 A * (sin_new - sin_old) * s_nb)

            # Metropolis criterion
            accept = (dE < 0) | (np.random.random(n_sites) < np.exp(-beta * dE))
            th[idx] = np.where(accept, th_new, th[idx])
            accepted += int(np.sum(accept))
            total += n_sites

        self.theta = th
        return accepted / max(total, 1)

    # ── Observables ───────────────────────────────────────────────────────────
    def magnetisation(self):
        mx = np.mean(np.cos(self.theta))
        my = np.mean(np.sin(self.theta))
        return float(np.sqrt(mx**2 + my**2)), float(mx), float(my)

    def energy_per_spin(self):
        return self._total_energy() / self.N

    def vortex_density(self):
        """Count vortex-antivortex pairs (2-D only)."""
        if self.dim != 2:
            return 0.0, 0.0
        th = self.theta[0]
        # Plaquette circulation
        p1 = np.roll(th, -1, axis=1)   # right
        p2 = np.roll(p1, -1, axis=0)   # right-up
        p3 = np.roll(th, -1, axis=0)   # up
        dph = []
        for a, b in [(th, p1), (p1, p2), (p2, p3), (p3, th)]:
            d = b - a
            d = (d + np.pi) % (2 * np.pi) - np.pi
            dph.append(d)
        circulation = dph[0] + dph[1] + dph[2] + dph[3]
        vortex    = float(np.sum(circulation > np.pi)) / self.N
        antivortex= float(np.sum(circulation < -np.pi)) / self.N
        return vortex, antivortex

    def correlation_function(self, max_r=None):
        """Spin-spin correlation G(r) = <S(0)·S(r)>."""
        if max_r is None:
            max_r = self.Lx // 2
        th = self.theta[0] if self.dim == 2 else self.theta[self.Lz//2]
        G = []
        for r in range(1, max_r + 1):
            th_r = np.roll(th, -r, axis=1)
            g = np.mean(np.cos(th) * np.cos(th_r) + np.sin(th) * np.sin(th_r))
            G.append(float(g))
        return np.arange(1, max_r + 1), np.array(G)

    def helicity_modulus(self):
        """Helicity modulus Υ — the 'superfluid stiffness' of the XY model."""
        th = self.theta
        J = self.J
        # Υ = (1/N)[<Σ cos(θ_i - θ_j)> - β<(Σ sin(θ_i-θ_j))²>]
        dx = th - np.roll(th, -1, axis=2)
        dy = th - np.roll(th, -1, axis=1)
        cos_sum = float(np.sum(np.cos(dx)) + np.sum(np.cos(dy)))
        sin_sq  = float((np.sum(np.sin(dx)) + np.sum(np.sin(dy)))**2)
        Upsilon = J * (cos_sum - self.beta * sin_sq) / self.N
        return Upsilon


# ══════════════════════════════════════════════════════════════════════════════
#  SIMULATION RUNNER  (runs in background thread)
# ══════════════════════════════════════════════════════════════════════════════
class SimulationRunner:
    def __init__(self, params, cif_data, progress_cb, done_cb, log_cb):
        self.params      = params
        self.cif_data    = cif_data
        self.progress_cb = progress_cb
        self.done_cb     = done_cb
        self.log_cb      = log_cb
        self.stop_flag   = False
        self.results     = {}

    def run(self):
        p = self.params
        J  = p["J"]
        A  = p["A"]
        Lx = p["Lx"]
        Ly = p["Ly"]
        Lz = p["Lz"]
        T_min  = p["T_min"]
        T_max  = p["T_max"]
        n_T    = p["n_T"]
        n_eq   = p["n_eq"]
        n_meas = p["n_meas"]
        delta  = p["delta"]
        A_values = p.get("A_values", [A])

        temps = np.linspace(T_min, T_max, n_T)
        total_steps = n_T * len(A_values)
        step = 0

        all_results = {}

        for A_val in A_values:
            if self.stop_flag:
                break
            res = {
                "T": [], "M": [], "Mx": [], "My": [],
                "E": [], "chi": [], "Cv": [],
                "Upsilon": [], "vortex": [], "antivortex": [],
                "accept": []
            }
            self.log_cb(f"\n{'='*60}")
            self.log_cb(f"  Anisotropy A = {A_val:.3f} | J = {J:.3f}")
            self.log_cb(f"  Supercell: {Lx}×{Ly}×{Lz}  | N = {Lx*Ly*Lz}")
            self.log_cb(f"  T range: [{T_min:.2f}, {T_max:.2f}]  n_T={n_T}")
            self.log_cb(f"  Equilibration: {n_eq} | Measurement: {n_meas}")
            self.log_cb(f"{'='*60}\n")

            mc = XYFerromagnetMC(Lx, Ly, Lz, J=J, A=A_val, T=temps[0],
                                  n_cpu=RESOURCES["n_cpu"])

            for i, T in enumerate(temps):
                if self.stop_flag:
                    break
                mc.T    = T
                mc.beta = 1.0 / T if T > 1e-10 else 1e10

                # Equilibration
                for _ in range(n_eq):
                    mc._metropolis_sweep(delta=delta)

                # Measurement
                M_arr, E_arr, U_arr = [], [], []
                vx_arr, avx_arr, acc_arr = [], [], []

                for _ in range(n_meas):
                    acc = mc._metropolis_sweep(delta=delta)
                    m, mx, my = mc.magnetisation()
                    e = mc.energy_per_spin()
                    U = mc.helicity_modulus()
                    vx, avx = mc.vortex_density()
                    M_arr.append(m)
                    E_arr.append(e)
                    U_arr.append(U)
                    vx_arr.append(vx)
                    avx_arr.append(avx)
                    acc_arr.append(acc)

                M_arr  = np.array(M_arr)
                E_arr  = np.array(E_arr)
                M_mean = float(np.mean(M_arr))
                E_mean = float(np.mean(E_arr))
                M2     = float(np.mean(M_arr**2))
                E2     = float(np.mean(E_arr**2))
                N      = mc.N

                chi = N * (M2 - M_mean**2) / T
                Cv  = N * (E2 - E_mean**2) / (T**2)

                res["T"].append(T)
                res["M"].append(M_mean)
                res["E"].append(E_mean)
                res["chi"].append(float(chi))
                res["Cv"].append(float(Cv))
                res["Upsilon"].append(float(np.mean(U_arr)))
                res["vortex"].append(float(np.mean(vx_arr)))
                res["antivortex"].append(float(np.mean(avx_arr)))
                res["accept"].append(float(np.mean(acc_arr)))

                step += 1
                pct = step / total_steps * 100
                self.progress_cb(pct)
                self.log_cb(
                    f"  T={T:.4f}  M={M_mean:.4f}  E={E_mean:.4f}  "
                    f"χ={chi:.4f}  Cv={Cv:.4f}  Υ={np.mean(U_arr):.4f}  "
                    f"acc={np.mean(acc_arr):.3f}"
                )

            # Compute correlation function at T ≈ 0.5*T_max (near Tc)
            T_mid_idx = n_T // 2
            mc.T    = temps[T_mid_idx]
            mc.beta = 1.0 / mc.T
            for _ in range(n_eq):
                mc._metropolis_sweep(delta=delta)
            r_arr, G_arr = mc.correlation_function()
            res["corr_r"] = r_arr.tolist()
            res["corr_G"] = G_arr.tolist()

            all_results[f"A={A_val:.3f}"] = res

        self.results = all_results
        self.done_cb(all_results)


# ══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS & FITTING
# ══════════════════════════════════════════════════════════════════════════════
def find_Tc(T_arr, chi_arr):
    """Estimate Tc as the temperature of peak susceptibility."""
    idx = int(np.argmax(chi_arr))
    return float(T_arr[idx])

def power_law(T, Tc, beta_exp, M0):
    """M ~ M0 * |T - Tc|^beta for T < Tc."""
    t = np.abs(T - Tc)
    t = np.where(t < 1e-10, 1e-10, t)
    return M0 * t**beta_exp

def fit_critical_exponents(T_arr, M_arr, Tc):
    T_arr = np.array(T_arr)
    M_arr = np.array(M_arr)
    mask = (T_arr < Tc) & (M_arr > 0.05)
    if np.sum(mask) < 4:
        return None, None, None
    try:
        popt, _ = curve_fit(power_law, T_arr[mask], M_arr[mask],
                            p0=[Tc, 0.3, 1.0], maxfev=5000)
        return float(popt[0]), float(popt[1]), float(popt[2])
    except Exception:
        return None, None, None

def corr_length_fit(r_arr, G_arr):
    """G(r) ~ exp(-r/ξ) → extract correlation length ξ."""
    r = np.array(r_arr, dtype=float)
    G = np.array(G_arr, dtype=float)
    pos = G > 0
    if np.sum(pos) < 3:
        return None
    try:
        def exp_decay(r, xi, A):
            return A * np.exp(-r / xi)
        popt, _ = curve_fit(exp_decay, r[pos], G[pos],
                            p0=[r[-1]/2, G[0]], maxfev=3000)
        return float(popt[0])
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  SAVE RESULTS TO TXT
# ══════════════════════════════════════════════════════════════════════════════
def save_results_txt(all_results, cif_data, params, filepath):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []
    lines.append("=" * 72)
    lines.append("  EQUILIBRIUM RESPONSE — ANISOTROPIC XY FERROMAGNET")
    lines.append("  Monte Carlo Simulation Results")
    lines.append(f"  Generated: {now}")
    lines.append("=" * 72)
    lines.append("")
    lines.append("CRYSTAL INFORMATION (from CIF)")
    lines.append(f"  Formula       : {cif_data.get('formula','?')}")
    lines.append(f"  Space group   : {cif_data.get('space_group','?')}")
    lines.append(f"  a = {cif_data['a']:.4f} Å  b = {cif_data['b']:.4f} Å  c = {cif_data['c']:.4f} Å")
    lines.append(f"  Volume        : {cif_data['volume']:.4f} Å³")
    lines.append(f"  Atom types    : {cif_data['atom_types']}")
    lines.append("")
    lines.append("SIMULATION PARAMETERS")
    for k, v in params.items():
        lines.append(f"  {k:20s}: {v}")
    lines.append("")
    lines.append("COMPUTE BACKEND")
    lines.append(f"  CUDA available: {RESOURCES['cuda']}")
    lines.append(f"  CPU cores     : {RESOURCES['n_cpu']}")
    lines.append("")

    for label, res in all_results.items():
        T_arr   = res["T"]
        M_arr   = res["M"]
        E_arr   = res["E"]
        chi_arr = res["chi"]
        Cv_arr  = res["Cv"]
        U_arr   = res["Upsilon"]
        vx_arr  = res["vortex"]

        Tc = find_Tc(T_arr, chi_arr)
        Tc_fit, beta_exp, _ = fit_critical_exponents(T_arr, M_arr, Tc)
        xi = corr_length_fit(res.get("corr_r", []), res.get("corr_G", []))

        lines.append("")
        lines.append(f"{'─'*72}")
        lines.append(f"  RESULTS FOR {label}")
        lines.append(f"{'─'*72}")
        lines.append(f"  Estimated Tc (χ peak)      : {Tc:.4f}")
        if Tc_fit is not None:
            lines.append(f"  Fitted Tc                  : {Tc_fit:.4f}")
            lines.append(f"  Critical exponent β        : {beta_exp:.4f}")
        if xi is not None:
            lines.append(f"  Correlation length ξ       : {xi:.4f}")
        lines.append("")
        lines.append("  T          M          E(per spin) χ          Cv         Υ          n_vortex")
        lines.append("  " + "-" * 90)
        for i in range(len(T_arr)):
            lines.append(
                f"  {T_arr[i]:.4f}   {M_arr[i]:.6f}  {E_arr[i]:.6f}  "
                f"{chi_arr[i]:.6f}  {Cv_arr[i]:.6f}  {U_arr[i]:.6f}  {vx_arr[i]:.6f}"
            )
        if "corr_r" in res and res["corr_r"]:
            lines.append("")
            lines.append("  SPIN CORRELATION FUNCTION G(r)")
            lines.append("  r       G(r)")
            for r, g in zip(res["corr_r"], res["corr_G"]):
                lines.append(f"  {r:4d}    {g:.6f}")

    lines.append("")
    lines.append("=" * 72)
    lines.append("  END OF RESULTS")
    lines.append("=" * 72)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ══════════════════════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════════════════════
COLORS = ["#4FC3F7", "#81C784", "#FFB74D", "#F06292", "#CE93D8", "#80CBC4"]
DARK_BG  = "#0F1117"
PANEL_BG = "#1A2533"
TEXT_COL = "#E0E0E0"

def make_plots(all_results, params):
    """Create a comprehensive multi-panel figure."""
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 14), facecolor=DARK_BG)
    fig.suptitle("Equilibrium Response — Anisotropic XY Ferromagnet",
                 fontsize=16, color=TEXT_COL, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.36,
                           left=0.07, right=0.97, top=0.93, bottom=0.07)

    ax_M    = fig.add_subplot(gs[0, 0])   # Magnetisation vs T
    ax_chi  = fig.add_subplot(gs[0, 1])   # Susceptibility vs T
    ax_Cv   = fig.add_subplot(gs[0, 2])   # Specific heat vs T
    ax_E    = fig.add_subplot(gs[1, 0])   # Energy vs T
    ax_U    = fig.add_subplot(gs[1, 1])   # Helicity modulus Υ
    ax_vx   = fig.add_subplot(gs[1, 2])   # Vortex density
    ax_corr = fig.add_subplot(gs[2, 0])   # Correlation function G(r)
    ax_Tc   = fig.add_subplot(gs[2, 1])   # Tc vs Anisotropy
    ax_acc  = fig.add_subplot(gs[2, 2])   # Acceptance rate vs T

    style_axes = [ax_M, ax_chi, ax_Cv, ax_E, ax_U, ax_vx, ax_corr, ax_Tc, ax_acc]
    for ax in style_axes:
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=TEXT_COL, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.xaxis.label.set_color(TEXT_COL)
        ax.yaxis.label.set_color(TEXT_COL)
        ax.title.set_color(TEXT_COL)

    Tc_list = []
    A_list  = []

    for idx, (label, res) in enumerate(all_results.items()):
        color = COLORS[idx % len(COLORS)]
        T   = res["T"]
        M   = res["M"]
        E   = res["E"]
        chi = res["chi"]
        Cv  = res["Cv"]
        U   = res["Upsilon"]
        vx  = res["vortex"]
        avx = res["antivortex"]
        acc = res["accept"]

        Tc = find_Tc(T, chi)
        Tc_list.append(Tc)
        try:
            A_val = float(label.split("=")[1])
        except Exception:
            A_val = idx
        A_list.append(A_val)

        lw = 1.8
        # Magnetisation
        ax_M.plot(T, M, color=color, lw=lw, label=label, marker="o", ms=2)
        ax_M.axvline(Tc, color=color, lw=0.8, ls="--", alpha=0.5)

        # Susceptibility
        ax_chi.plot(T, chi, color=color, lw=lw, label=label, marker="o", ms=2)
        ax_chi.axvline(Tc, color=color, lw=0.8, ls="--", alpha=0.5)

        # Specific heat
        ax_Cv.plot(T, Cv, color=color, lw=lw, label=label, marker="o", ms=2)

        # Energy
        ax_E.plot(T, E, color=color, lw=lw, label=label, marker="o", ms=2)

        # Helicity modulus
        ax_U.plot(T, U, color=color, lw=lw, label=label, marker="o", ms=2)

        # Vortex
        ax_vx.plot(T, vx, color=color, lw=lw, label=f"{label} V+", marker="o", ms=2)
        ax_vx.plot(T, avx, color=color, lw=lw, ls=":", label=f"{label} V−", marker="s", ms=2, alpha=0.7)

        # Correlation
        if "corr_r" in res and res["corr_r"]:
            r_arr = np.array(res["corr_r"])
            G_arr = np.array(res["corr_G"])
            ax_corr.semilogy(r_arr, np.abs(G_arr), color=color, lw=lw, label=label, marker="o", ms=2)
            xi = corr_length_fit(r_arr.tolist(), G_arr.tolist())
            if xi and xi > 0:
                r_fit = np.linspace(r_arr[0], r_arr[-1], 200)
                G_fit = G_arr[0] * np.exp(-r_fit / xi)
                ax_corr.semilogy(r_fit, np.abs(G_fit), color=color, lw=1, ls="--",
                                 alpha=0.6, label=f"ξ={xi:.2f}")

        # Acceptance
        ax_acc.plot(T, acc, color=color, lw=lw, label=label, marker="o", ms=2)

    # Tc vs A
    if len(A_list) > 1:
        srt = np.argsort(A_list)
        ax_Tc.plot(np.array(A_list)[srt], np.array(Tc_list)[srt],
                   color="#FFB74D", lw=2, marker="D", ms=5, label="Tc(A)")
    else:
        ax_Tc.scatter(A_list, Tc_list, color="#FFB74D", s=80, zorder=5)
        ax_Tc.set_xlim(max(0, A_list[0]-0.5), min(1.5, A_list[0]+0.5))

    # Labels
    ax_M.set_xlabel("Temperature T/J"); ax_M.set_ylabel("Magnetisation M")
    ax_M.set_title("Magnetisation"); ax_M.legend(fontsize=7, loc="upper right")

    ax_chi.set_xlabel("Temperature T/J"); ax_chi.set_ylabel("Susceptibility χ")
    ax_chi.set_title("Magnetic Susceptibility"); ax_chi.legend(fontsize=7)

    ax_Cv.set_xlabel("Temperature T/J"); ax_Cv.set_ylabel("Specific Heat Cv")
    ax_Cv.set_title("Specific Heat"); ax_Cv.legend(fontsize=7)

    ax_E.set_xlabel("Temperature T/J"); ax_E.set_ylabel("Energy / spin")
    ax_E.set_title("Internal Energy"); ax_E.legend(fontsize=7)

    ax_U.set_xlabel("Temperature T/J"); ax_U.set_ylabel("Υ  (Helicity Modulus)")
    ax_U.set_title("Helicity Modulus / BKT Indicator"); ax_U.legend(fontsize=7)

    ax_vx.set_xlabel("Temperature T/J"); ax_vx.set_ylabel("Vortex density (2D)")
    ax_vx.set_title("Vortex & Anti-Vortex Density"); ax_vx.legend(fontsize=7)

    ax_corr.set_xlabel("Distance r"); ax_corr.set_ylabel("G(r)  [log scale]")
    ax_corr.set_title("Spin Correlation Function"); ax_corr.legend(fontsize=7)

    ax_Tc.set_xlabel("Anisotropy A"); ax_Tc.set_ylabel("Tc / J")
    ax_Tc.set_title("Critical Temp. vs Anisotropy"); ax_Tc.legend(fontsize=7)

    ax_acc.set_xlabel("Temperature T/J"); ax_acc.set_ylabel("Acceptance rate")
    ax_acc.set_title("Metropolis Acceptance Rate"); ax_acc.legend(fontsize=7)
    ax_acc.set_ylim(0, 1)

    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN GUI
# ══════════════════════════════════════════════════════════════════════════════
class XYFerromagnetApp:
    def __init__(self, cif_file=None):
        self.cif_file   = cif_file
        self.cif_data   = {}
        self.sim_thread = None
        self.runner     = None
        self.all_results = {}

        self.root = tk.Tk()
        self.root.title("Equilibrium Response — Anisotropic XY Ferromagnet")
        self.root.geometry("1280x900")
        self.root.configure(bg=DARK_BG)

        self._build_gui()
        if cif_file:
            self._load_cif(cif_file)

        self.root.mainloop()

    # ── GUI Layout ────────────────────────────────────────────────────────────
    def _build_gui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton",   font=("Segoe UI", 10, "bold"), padding=8,
                         background="#1E90FF", foreground="white")
        style.configure("TLabel",    background=DARK_BG, foreground=TEXT_COL,
                         font=("Segoe UI", 10))
        style.configure("TFrame",    background=DARK_BG)
        style.configure("TNotebook", background=DARK_BG, tabmargins=[2,5,2,0])
        style.configure("TNotebook.Tab", background="#1A2533", foreground=TEXT_COL,
                         font=("Segoe UI", 10, "bold"), padding=[12,5])

        # ── Header ──────────────────────────────────────────────────────────
        hdr = tk.Frame(self.root, bg="#1A2533", height=90)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr,
                 text="ANISOTROPIC XY FERROMAGNET  —  EQUILIBRIUM SIMULATION",
                 font=("Segoe UI", 18, "bold"), bg="#1A2533", fg="#60A5FA"
                 ).pack(pady=10)
        resource_txt = (f"Backend: {'CUDA GPU' if RESOURCES['cuda'] else 'CPU'}  |  "
                        f"Cores: {RESOURCES['n_cpu']}  |  "
                        f"Numba JIT: {RESOURCES.get('numba', False)}")
        tk.Label(hdr, text=resource_txt, font=("Segoe UI", 9),
                 bg="#1A2533", fg="#94A3B8").pack()

        # ── Notebook ─────────────────────────────────────────────────────────
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=10, pady=8)

        self.tab_setup = ttk.Frame(nb);  nb.add(self.tab_setup,  text="  Setup & Parameters  ")
        self.tab_log   = ttk.Frame(nb);  nb.add(self.tab_log,    text="  Simulation Log  ")
        self.tab_plot  = ttk.Frame(nb);  nb.add(self.tab_plot,   text="  Results & Plots  ")
        self.tab_crit  = ttk.Frame(nb);  nb.add(self.tab_crit,   text="  Critical Analysis  ")

        self._build_setup_tab()
        self._build_log_tab()
        self._build_plot_tab()
        self._build_crit_tab()

    # ── Setup Tab ─────────────────────────────────────────────────────────────
    def _build_setup_tab(self):
        tab = self.tab_setup
        canvas = tk.Canvas(tab, bg=DARK_BG, highlightthickness=0)
        sb = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=DARK_BG)
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))

        def section(parent, title, pady=(14, 4)):
            f = tk.LabelFrame(parent, text=f"  {title}  ",
                               font=("Segoe UI", 11, "bold"),
                               bg=DARK_BG, fg="#60A5FA",
                               bd=1, relief="groove")
            f.pack(fill="x", padx=20, pady=pady)
            return f

        def row(parent, label, var, tooltip="", w=14, row_i=None):
            fr = tk.Frame(parent, bg=DARK_BG)
            fr.pack(fill="x", padx=10, pady=3)
            tk.Label(fr, text=label, bg=DARK_BG, fg=TEXT_COL,
                     font=("Segoe UI", 10), width=28, anchor="w").pack(side="left")
            ent = tk.Entry(fr, textvariable=var, width=w,
                           bg="#1E2937", fg="#CBD5E1",
                           insertbackground="white", font=("Consolas", 10))
            ent.pack(side="left", padx=4)
            if tooltip:
                tk.Label(fr, text=tooltip, bg=DARK_BG, fg="#64748B",
                         font=("Segoe UI", 9)).pack(side="left", padx=6)

        # CIF section
        cf = section(inner, "Crystal File (CIF)")
        ffr = tk.Frame(cf, bg=DARK_BG); ffr.pack(fill="x", padx=10, pady=6)
        self.v_cif = tk.StringVar(value=self.cif_file or "No CIF loaded")
        tk.Label(ffr, text="CIF File:", bg=DARK_BG, fg=TEXT_COL, width=14, anchor="w").pack(side="left")
        tk.Entry(ffr, textvariable=self.v_cif, width=50,
                 bg="#1E2937", fg="#CBD5E1", font=("Consolas", 9)).pack(side="left", padx=4)
        ttk.Button(ffr, text="Browse", command=self._browse_cif, width=10).pack(side="left", padx=4)

        self.cif_info_text = tk.Text(cf, height=6, bg="#1E2937", fg="#94A3B8",
                                      font=("Consolas", 9), state="disabled")
        self.cif_info_text.pack(fill="x", padx=10, pady=(4, 8))

        # Supercell
        sc_f = section(inner, "Supercell Dimensions")
        self.v_Lx = tk.IntVar(value=20)
        self.v_Ly = tk.IntVar(value=20)
        self.v_Lz = tk.IntVar(value=1)
        row(sc_f, "Lx (x-dimension):", self.v_Lx, "# unit cells along x")
        row(sc_f, "Ly (y-dimension):", self.v_Ly, "# unit cells along y")
        row(sc_f, "Lz (z-dimension):", self.v_Lz, "1 = 2D, >1 = 3D")

        # Physics
        ph_f = section(inner, "Physical Parameters")
        self.v_J  = tk.DoubleVar(value=1.0)
        self.v_A  = tk.DoubleVar(value=1.0)
        row(ph_f, "Exchange coupling J:", self.v_J, "meV (or 1.0 = dimensionless)")
        row(ph_f, "Anisotropy A:", self.v_A,
            "1.0 = isotropic XY,  0.0 = Ising,  intermediate = anisotropic")

        # Anisotropy scan
        as_f = section(inner, "Anisotropy Scan (optional)")
        self.v_A_scan = tk.BooleanVar(value=False)
        self.v_A_min  = tk.DoubleVar(value=0.2)
        self.v_A_max  = tk.DoubleVar(value=1.0)
        self.v_A_n    = tk.IntVar(value=5)
        chk = tk.Checkbutton(as_f, text="Enable anisotropy scan (sweep A from A_min to A_max)",
                              variable=self.v_A_scan, bg=DARK_BG, fg=TEXT_COL,
                              selectcolor="#1E2937", font=("Segoe UI", 10))
        chk.pack(anchor="w", padx=10, pady=4)
        row(as_f, "A_min:", self.v_A_min)
        row(as_f, "A_max:", self.v_A_max)
        row(as_f, "Number of A values:", self.v_A_n)

        # Temperature
        tp_f = section(inner, "Temperature Range")
        self.v_T_min = tk.DoubleVar(value=0.1)
        self.v_T_max = tk.DoubleVar(value=3.0)
        self.v_n_T   = tk.IntVar(value=30)
        row(tp_f, "T_min (in units of J/k_B):", self.v_T_min)
        row(tp_f, "T_max:", self.v_T_max)
        row(tp_f, "Number of T points:", self.v_n_T, "resolution of T-scan")

        # MC parameters
        mc_f = section(inner, "Monte Carlo Parameters")
        self.v_n_eq   = tk.IntVar(value=500)
        self.v_n_meas = tk.IntVar(value=300)
        self.v_delta  = tk.DoubleVar(value=0.5)
        row(mc_f, "Equilibration steps:", self.v_n_eq, "sweeps before measurement")
        row(mc_f, "Measurement sweeps:", self.v_n_meas, "sweeps for averaging")
        row(mc_f, "Step size δ (×π):", self.v_delta,
            "proposal angle ∈ (−δπ, +δπ); ~0.5 gives ~50% acceptance")

        # Output
        out_f = section(inner, "Output")
        self.v_outdir = tk.StringVar(value=os.path.dirname(self.cif_file) if self.cif_file else os.getcwd())
        fr_o = tk.Frame(out_f, bg=DARK_BG); fr_o.pack(fill="x", padx=10, pady=6)
        tk.Label(fr_o, text="Output directory:", bg=DARK_BG, fg=TEXT_COL,
                 width=20, anchor="w").pack(side="left")
        tk.Entry(fr_o, textvariable=self.v_outdir, width=50,
                 bg="#1E2937", fg="#CBD5E1", font=("Consolas", 9)).pack(side="left", padx=4)
        ttk.Button(fr_o, text="Browse", command=self._browse_outdir, width=10).pack(side="left")

        # Buttons
        btn_f = tk.Frame(inner, bg=DARK_BG)
        btn_f.pack(pady=20)
        self.btn_run = ttk.Button(btn_f, text=" ▶  RUN SIMULATION",
                                   command=self._start_simulation, width=28)
        self.btn_run.pack(side="left", padx=10)
        self.btn_stop = ttk.Button(btn_f, text=" ■  STOP",
                                    command=self._stop_simulation, width=14,
                                    state="disabled")
        self.btn_stop.pack(side="left", padx=10)

        # Progress
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(inner, variable=self.progress_var,
                                             maximum=100, length=700)
        self.progress_bar.pack(pady=8)
        self.progress_label = tk.Label(inner, text="Ready.", bg=DARK_BG,
                                        fg="#94A3B8", font=("Segoe UI", 9))
        self.progress_label.pack()

    # ── Log Tab ───────────────────────────────────────────────────────────────
    def _build_log_tab(self):
        fr = tk.Frame(self.tab_log, bg=DARK_BG); fr.pack(fill="both", expand=True)
        self.log_text = tk.Text(fr, bg="#0A0E14", fg="#A8B8C8",
                                 font=("Consolas", 9), wrap="none", state="disabled")
        sb_y = ttk.Scrollbar(fr, orient="vertical",   command=self.log_text.yview)
        sb_x = ttk.Scrollbar(fr, orient="horizontal", command=self.log_text.xview)
        self.log_text.configure(yscrollcommand=sb_y.set, xscrollcommand=sb_x.set)
        sb_y.pack(side="right",  fill="y")
        sb_x.pack(side="bottom", fill="x")
        self.log_text.pack(fill="both", expand=True)

    # ── Plot Tab ──────────────────────────────────────────────────────────────
    def _build_plot_tab(self):
        self.plot_container = tk.Frame(self.tab_plot, bg=DARK_BG)
        self.plot_container.pack(fill="both", expand=True)
        btn_fr = tk.Frame(self.tab_plot, bg=DARK_BG)
        btn_fr.pack(pady=6)
        ttk.Button(btn_fr, text="Save Figure as PNG",
                   command=self._save_figure, width=22).pack(side="left", padx=8)
        ttk.Button(btn_fr, text="Refresh Plots",
                   command=self._refresh_plots, width=16).pack(side="left", padx=8)

    # ── Critical Analysis Tab ─────────────────────────────────────────────────
    def _build_crit_tab(self):
        self.crit_text = tk.Text(self.tab_crit, bg="#0A0E14", fg="#CBD5E1",
                                  font=("Consolas", 10), wrap="none", state="disabled")
        sb = ttk.Scrollbar(self.tab_crit, orient="vertical", command=self.crit_text.yview)
        self.crit_text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.crit_text.pack(fill="both", expand=True, padx=8, pady=8)

    # ── Actions ───────────────────────────────────────────────────────────────
    def _browse_cif(self):
        path = filedialog.askopenfilename(filetypes=[("CIF Files", "*.cif")])
        if path:
            self.v_cif.set(path)
            self._load_cif(path)

    def _browse_outdir(self):
        d = filedialog.askdirectory()
        if d:
            self.v_outdir.set(d)

    def _load_cif(self, path):
        self.cif_file = path
        self.cif_data = parse_cif(path)
        info = (
            f"Formula     : {self.cif_data.get('formula','?')}\n"
            f"Space group : {self.cif_data.get('space_group','?')}\n"
            f"a={self.cif_data['a']:.4f} Å  b={self.cif_data['b']:.4f} Å  "
            f"c={self.cif_data['c']:.4f} Å\n"
            f"Volume      : {self.cif_data['volume']:.4f} Å³\n"
            f"Atom types  : {self.cif_data['atom_types']}\n"
            f"J estimate  : {self.cif_data['J_estimate']:.4f} (from lattice param.)"
        )
        self.cif_info_text.config(state="normal")
        self.cif_info_text.delete(1.0, "end")
        self.cif_info_text.insert("end", info)
        self.cif_info_text.config(state="disabled")
        # Auto-fill J
        self.v_J.set(round(self.cif_data["J_estimate"], 4))
        self._log(f"CIF loaded: {os.path.basename(path)}")
        self._log(f"  Formula: {self.cif_data.get('formula','?')}  |  "
                  f"a={self.cif_data['a']:.4f} Å  J≈{self.cif_data['J_estimate']:.4f}")

    def _log(self, msg):
        def _do():
            self.log_text.config(state="normal")
            self.log_text.insert("end", msg + "\n")
            self.log_text.see("end")
            self.log_text.config(state="disabled")
        self.root.after(0, _do)

    def _set_progress(self, pct):
        def _do():
            self.progress_var.set(pct)
            self.progress_label.config(
                text=f"Progress: {pct:.1f}%  |  "
                     f"{'Running...' if pct < 100 else 'Done!'}")
        self.root.after(0, _do)

    def _start_simulation(self):
        # Validate CIF
        if not self.cif_file or not os.path.exists(self.cif_file):
            messagebox.showwarning("No CIF", "Please load a valid CIF file first.")
            return

        # Build A_values
        if self.v_A_scan.get():
            A_values = list(np.linspace(self.v_A_min.get(), self.v_A_max.get(),
                                         int(self.v_A_n.get())))
        else:
            A_values = [self.v_A.get()]

        params = {
            "J":      self.v_J.get(),
            "A":      self.v_A.get(),
            "Lx":     self.v_Lx.get(),
            "Ly":     self.v_Ly.get(),
            "Lz":     self.v_Lz.get(),
            "T_min":  self.v_T_min.get(),
            "T_max":  self.v_T_max.get(),
            "n_T":    self.v_n_T.get(),
            "n_eq":   self.v_n_eq.get(),
            "n_meas": self.v_n_meas.get(),
            "delta":  self.v_delta.get(),
            "A_values": A_values,
        }
        self.sim_params = params

        self.btn_run.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.progress_var.set(0)

        self.runner = SimulationRunner(
            params, self.cif_data,
            progress_cb=self._set_progress,
            done_cb=self._simulation_done,
            log_cb=self._log
        )
        self.sim_thread = threading.Thread(target=self.runner.run, daemon=True)
        self.sim_thread.start()

    def _stop_simulation(self):
        if self.runner:
            self.runner.stop_flag = True
        self.btn_run.config(state="normal")
        self.btn_stop.config(state="disabled")
        self._log("\n[Simulation stopped by user]")

    def _simulation_done(self, all_results):
        self.all_results = all_results
        def _do():
            self.btn_run.config(state="normal")
            self.btn_stop.config(state="disabled")
            self._save_results_auto()
            self._refresh_plots()
            self._update_critical_analysis()
            # Switch to plots tab
            nb = self.root.winfo_children()[-1]  # notebook
            for w in self.root.winfo_children():
                if isinstance(w, ttk.Notebook):
                    w.select(2)
        self.root.after(0, _do)

    def _save_results_auto(self):
        outdir = self.v_outdir.get()
        os.makedirs(outdir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        txt_path = os.path.join(outdir, f"XY_equilibrium_{ts}.txt")
        try:
            save_results_txt(self.all_results, self.cif_data,
                             self.sim_params, txt_path)
            self._log(f"\n✔ Results saved → {txt_path}")
        except Exception as e:
            self._log(f"\n✘ Save error: {e}")

    def _refresh_plots(self):
        if not self.all_results:
            return
        for w in self.plot_container.winfo_children():
            w.destroy()
        try:
            fig = make_plots(self.all_results, self.sim_params)
            canvas = FigureCanvasTkAgg(fig, master=self.plot_container)
            canvas.draw()
            toolbar = NavigationToolbar2Tk(canvas, self.plot_container)
            toolbar.update()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self._current_fig = fig
        except Exception as e:
            self._log(f"Plot error: {e}")

    def _save_figure(self):
        if not hasattr(self, "_current_fig"):
            messagebox.showinfo("No plot", "Run a simulation first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")]
        )
        if path:
            self._current_fig.savefig(path, dpi=200, bbox_inches="tight",
                                       facecolor=DARK_BG)
            self._log(f"Figure saved → {path}")

    def _update_critical_analysis(self):
        lines = []
        lines.append("=" * 70)
        lines.append("  CRITICAL ANALYSIS SUMMARY")
        lines.append(f"  Crystal: {self.cif_data.get('formula','?')}")
        lines.append("=" * 70)
        lines.append("")
        for label, res in self.all_results.items():
            T   = res["T"]
            M   = res["M"]
            chi = res["chi"]
            Cv  = res["Cv"]
            U   = res["Upsilon"]

            Tc = find_Tc(T, chi)
            Tc_cv = float(T[int(np.argmax(Cv))]) if Cv else Tc
            Tc_U  = None
            # BKT criterion: Υ(Tc) = 2Tc/π
            for i in range(len(T)-1):
                if U[i] > 0 and U[i+1] < 2*T[i+1]/np.pi:
                    Tc_U = (T[i] + T[i+1]) / 2
                    break

            Tc_fit, beta_exp, _ = fit_critical_exponents(T, M, Tc)
            xi = corr_length_fit(res.get("corr_r", []), res.get("corr_G", []))

            lines.append(f"  {label}")
            lines.append(f"  {'─'*60}")
            lines.append(f"    Tc (χ peak)        : {Tc:.4f} J/k_B")
            lines.append(f"    Tc (Cv peak)       : {Tc_cv:.4f} J/k_B")
            if Tc_U:
                lines.append(f"    Tc (BKT criterion) : {Tc_U:.4f} J/k_B")
            if Tc_fit:
                lines.append(f"    Tc (power-law fit) : {Tc_fit:.4f} J/k_B")
                lines.append(f"    Critical exponent β: {beta_exp:.4f}")
                lines.append(f"    (Ising 2D: β=0.125; XY: β≈0.23; 3D XY: β≈0.345)")
                if   beta_exp < 0.15:
                    lines.append(f"    → Behaviour consistent with 2D Ising universality class")
                elif beta_exp < 0.28:
                    lines.append(f"    → Behaviour consistent with 2D XY / BKT universality")
                else:
                    lines.append(f"    → Behaviour consistent with 3D XY universality class")
            if xi:
                lines.append(f"    Correlation length ξ: {xi:.4f} lattice spacings")
            lines.append("")

        lines.append("NOTES")
        lines.append("  • Hamiltonian: H = -J Σ_{<ij>} (Sx_i Sx_j + A Sy_i Sy_j)")
        lines.append("  • Vortex density rises sharply at the BKT temperature T_BKT")
        lines.append("  • The helicity modulus Υ drops to zero at T_BKT")
        lines.append("  • BKT criterion: Υ(T_BKT) = 2k_B T_BKT / π")
        lines.append("  • For A→0 system crosses over to Ising universality")
        lines.append("  • Finite-size scaling: Tc(L) ~ Tc(∞) + const/L²")

        self.crit_text.config(state="normal")
        self.crit_text.delete(1.0, "end")
        self.crit_text.insert("end", "\n".join(lines))
        self.crit_text.config(state="disabled")


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def check_dependencies():
    missing = []
    for lib in ["numpy", "matplotlib", "scipy"]:
        try:
            __import__(lib)
        except ImportError:
            missing.append(lib)
    return missing

def launch(cif_file=None):
    missing = check_dependencies()
    if missing:
        root = tk.Tk(); root.withdraw()
        messagebox.showerror(
            "Missing Libraries",
            f"The following required libraries are missing:\n\n"
            + "\n".join(f"  • {m}" for m in missing)
            + "\n\nPlease install them with:\n"
            + f"  pip install {' '.join(missing)}\n\n"
            + "Then restart the application."
        )
        root.destroy()
        sys.exit(1)
    XYFerromagnetApp(cif_file=cif_file)


if __name__ == "__main__":
    cif = sys.argv[1] if len(sys.argv) > 1 else None
    launch(cif)