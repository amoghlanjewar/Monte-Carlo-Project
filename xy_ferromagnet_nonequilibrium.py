"""
==============================================================================
  Non-Equilibrium Response of Anisotropic XY Ferromagnet — Monte Carlo
  ----------------------------------------------------------------------------
  References:
    • Hohenberg & Halperin, Rev. Mod. Phys. 49, 435 (1977)  — dynamic scaling
    • Bray, Adv. Phys. 43, 357 (1994)                       — coarsening / growth laws
    • Chakrabarti & Acharyya, Rev. Mod. Phys. 71, 847 (1999)— DPT & hysteresis
    • Janssen, in "From Phase Transitions to Chaos" (1992)   — critical slowing down
    • Cugliandolo & Kurchan, PRL 71, 173 (1993)              — aging / two-time corr.
    • Goldenfeld, "Lectures on Phase Transitions" (1992)     — general background

  Hamiltonian (zero-field):
    H = -J Σ_{<ij>} (Sx_i Sx_j + A Sy_i Sy_j)
  With oscillating field (DPT module):
    H = -J Σ_{<ij>} (Sx_i Sx_j + A Sy_i Sy_j) - h(t) Σ_i Sx_i
    h(t) = h0 sin(ω t)

  Studies implemented
  -------------------
  A. Relaxation Dynamics   — M(t) from ordered / disordered initial state
  B. Critical Slowing Down — τ ~ |T-Tc|^{-zν}; extract dynamic exponent z
  C. Quench Dynamics       — domain growth L(t) ~ t^{1/z} after T_high → T_low
  D. Aging / Two-time corr.— C(t, t_w); FDT violations
  E. Dynamic Phase Transition — hysteresis, dynamic order param Q vs h0, ω
==============================================================================
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import os, sys, time, datetime, warnings
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  COMPUTE RESOURCE DETECTION
# ─────────────────────────────────────────────────────────────────────────────
def detect_resources():
    info = {"cuda": False, "n_cpu": 1, "numba": False}
    try:
        import multiprocessing
        info["n_cpu"] = multiprocessing.cpu_count()
    except Exception:
        pass
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
        info["cuda"] = True
    except Exception:
        pass
    try:
        import numba; info["numba"] = True
    except Exception:
        pass
    return info

RESOURCES = detect_resources()

# ─────────────────────────────────────────────────────────────────────────────
#  THEME CONSTANTS  (match equilibrium tool)
# ─────────────────────────────────────────────────────────────────────────────
DARK_BG  = "#0F1117"
PANEL_BG = "#1A2533"
TEXT_COL = "#E0E0E0"
COLORS   = ["#4FC3F7","#81C784","#FFB74D","#F06292","#CE93D8","#80CBC4","#FFCC80","#A5D6A7"]

# ─────────────────────────────────────────────────────────────────────────────
#  CIF PARSER  (identical to equilibrium tool)
# ─────────────────────────────────────────────────────────────────────────────
def parse_cif(filepath):
    data = {"formula":"Unknown","space_group":"Unknown",
            "a":7.2,"b":7.2,"c":7.2,"alpha":90.,"beta":90.,"gamma":90.,
            "volume":373.,"atoms":[],"atom_types":{},"J_estimate":1.0}
    try:
        with open(filepath,"r",encoding="utf-8",errors="ignore") as f:
            lines = f.readlines()
        in_atom = False; atom_labels = []
        for line in lines:
            s = line.strip()
            if "_chemical_formula_sum" in s:
                try: data["formula"]=s.split()[-1].strip("'\"")
                except: pass
            if "_symmetry_space_group_name_H-M" in s:
                try: data["space_group"]=s.split(None,1)[1].strip().strip("'\"")
                except: pass
            for key,field in [("_cell_length_a","a"),("_cell_length_b","b"),
                               ("_cell_length_c","c"),("_cell_angle_alpha","alpha"),
                               ("_cell_angle_beta","beta"),("_cell_angle_gamma","gamma"),
                               ("_cell_volume","volume")]:
                if s.startswith(key):
                    try: data[field]=float(s.split()[-1].replace("(","").replace(")",""))
                    except: pass
            if "loop_" in s: in_atom=False; atom_labels=[]
            elif s.startswith("_atom_site_"):
                in_atom=True; atom_labels.append(s.replace("_atom_site_",""))
            elif in_atom and s and not s.startswith("_") and not s.startswith("#"):
                parts=line.split()
                if len(parts)>=len(atom_labels) and atom_labels:
                    ai=dict(zip(atom_labels,parts)); data["atoms"].append(ai)
                    sym=ai.get("type_symbol",ai.get("label","?"))
                    sym="".join(c for c in sym if c.isalpha())
                    if sym: data["atom_types"][sym]=data["atom_types"].get(sym,0)+1
        if data["a"]>0: data["J_estimate"]=round(7.2/data["a"],4)
    except Exception as e:
        data["error"]=str(e)
    return data

# ─────────────────────────────────────────────────────────────────────────────
#  CORE LATTICE ENGINE
# ─────────────────────────────────────────────────────────────────────────────
class XYLattice:
    """
    2-D or 3-D anisotropic XY lattice.
    Spins: unit vectors in XY-plane  →  angle θ ∈ [0, 2π).
    H = -J Σ_{<ij>} (cos θ_i cos θ_j  +  A sin θ_i sin θ_j)
      = -J Σ_{<ij>} cos(θ_i - θ_j + φ_A)   (effective form)
    """
    def __init__(self, Lx, Ly, Lz=1, J=1.0, A=1.0):
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.N  = Lx * Ly * Lz
        self.J  = float(J)
        self.A  = float(A)
        self.dim = 3 if Lz > 1 else 2
        self.theta = np.random.uniform(0, 2*np.pi, (Lz, Ly, Lx))

    def set_ordered(self):
        """Fully ordered initial state (all spins → 0)."""
        self.theta[:] = 0.0

    def set_disordered(self):
        """Fully random initial state."""
        self.theta = np.random.uniform(0, 2*np.pi, (self.Lz, self.Ly, self.Lx))

    # ── Neighbour bond energy term ─────────────────────────────────────────
    def _bond(self, th_i, th_j):
        return self.J * (np.cos(th_i)*np.cos(th_j) + self.A*np.sin(th_i)*np.sin(th_j))

    # ── Full energy (per spin) ─────────────────────────────────────────────
    def energy_per_spin(self, h_field=0.0):
        th = self.theta
        J, A = self.J, self.A
        dx = np.roll(th,-1,axis=2); dy = np.roll(th,-1,axis=1)
        E = -(J*(np.cos(th)*np.cos(dx)+A*np.sin(th)*np.sin(dx))
             +J*(np.cos(th)*np.cos(dy)+A*np.sin(th)*np.sin(dy)))
        if self.dim==3:
            dz=np.roll(th,-1,axis=0)
            E -= J*(np.cos(th)*np.cos(dz)+A*np.sin(th)*np.sin(dz))
        if h_field != 0.0:
            E -= h_field * np.cos(th)          # field couples to Sx = cos θ
        return float(np.sum(E))/self.N

    # ── Magnetisation ─────────────────────────────────────────────────────
    def magnetisation(self):
        mx = float(np.mean(np.cos(self.theta)))
        my = float(np.mean(np.sin(self.theta)))
        return float(np.sqrt(mx**2+my**2)), mx, my

    # ── Metropolis sweep (checkerboard, vectorised) ────────────────────────
    def sweep(self, beta, delta=0.5, h_field=0.0):
        J, A = self.J, self.A
        th   = self.theta
        accepted = 0; total = 0
        for parity in (0, 1):
            iz,iy,ix = np.meshgrid(np.arange(self.Lz),np.arange(self.Ly),
                                   np.arange(self.Lx),indexing="ij")
            mask = ((ix+iy+iz)%2)==parity
            idx  = np.where(mask)
            n    = len(idx[0])
            dth  = np.random.uniform(-delta*np.pi, delta*np.pi, n)
            th_new = th[idx] + dth

            cos_o=np.cos(th[idx]); sin_o=np.sin(th[idx])
            cos_n=np.cos(th_new);  sin_n=np.sin(th_new)
            dE = np.zeros(n)
            # 4 (or 6) neighbours
            for shift,ax in [(-1,2),(1,2),(-1,1),(1,1)]:
                nb=np.roll(th,shift,axis=ax)[idx]
                c_nb=np.cos(nb); s_nb=np.sin(nb)
                dE += -J*((cos_n-cos_o)*c_nb + A*(sin_n-sin_o)*s_nb)
            if self.dim==3:
                for shift in (-1,1):
                    nb=np.roll(th,shift,axis=0)[idx]
                    c_nb=np.cos(nb); s_nb=np.sin(nb)
                    dE += -J*((cos_n-cos_o)*c_nb + A*(sin_n-sin_o)*s_nb)
            if h_field != 0.0:
                dE += -h_field*(cos_n - cos_o)          # Zeeman term

            acc = (dE<0)|(np.random.random(n)<np.exp(-beta*np.clip(dE,-500,500)))
            th[idx] = np.where(acc, th_new, th[idx])
            accepted += int(np.sum(acc)); total += n
        self.theta = th
        return accepted/max(total,1)

    # ── Spin-spin correlation in x-direction ──────────────────────────────
    def correlation_x(self, max_r=None):
        if max_r is None: max_r = self.Lx//2
        th = self.theta[0] if self.dim==2 else self.theta[self.Lz//2]
        G=[]
        for r in range(1, max_r+1):
            th_r=np.roll(th,-r,axis=1)
            G.append(float(np.mean(np.cos(th)*np.cos(th_r)+np.sin(th)*np.sin(th_r))))
        return np.arange(1,max_r+1), np.array(G)

    # ── Domain size (characteristic length from correlation) ───────────────
    def domain_size(self):
        """L(t) = ∫ G(r) dr  (first moment of correlation function)."""
        r, G = self.correlation_x(max_r=min(self.Lx//2, 30))
        pos  = G > 0
        if np.sum(pos) < 2: return 1.0
        return float(np.trapz(G[pos]*r[pos], r[pos]) / np.trapz(np.abs(G[pos]), r[pos]))

    # ── Vortex count (2D only) ─────────────────────────────────────────────
    def vortex_count(self):
        if self.dim != 2: return 0, 0
        th = self.theta[0]
        d1=(np.roll(th,-1,axis=1)-th); d1=(d1+np.pi)%(2*np.pi)-np.pi
        d2=(np.roll(th,-1,axis=0)-np.roll(th,-1,axis=1))
        d2=(d2+np.pi)%(2*np.pi)-np.pi
        d3=(np.roll(th,1,axis=1)-np.roll(th,-1,axis=0))
        d3=(d3+np.pi)%(2*np.pi)-np.pi
        d4=(th-np.roll(th,1,axis=1)); d4=(d4+np.pi)%(2*np.pi)-np.pi
        circ=d1+d2+d3+d4
        return int(np.sum(circ>np.pi)), int(np.sum(circ<-np.pi))

# ─────────────────────────────────────────────────────────────────────────────
#  STUDY A — RELAXATION DYNAMICS
# ─────────────────────────────────────────────────────────────────────────────
def run_relaxation(params, log_cb, progress_cb, stop_flag):
    """
    Track M(t) from ordered and disordered states at several temperatures.
    Fit exponential / power-law decay to extract relaxation time τ.
    """
    J   = params["J"]; A = params["A"]
    Lx  = params["Lx"]; Ly = params["Ly"]; Lz = params["Lz"]
    T_vals  = np.linspace(params["T_relax_min"], params["T_relax_max"], params["n_T_relax"])
    n_steps = params["n_steps_relax"]
    delta   = params["delta"]
    ic_list = params["init_conditions"]   # list of "ordered","disordered"

    results = {"T":[], "tau_ordered":[], "tau_disordered":[], "M_t":{}}

    total = len(T_vals) * len(ic_list)
    done  = 0
    for T in T_vals:
        if stop_flag[0]: break
        beta = 1.0/max(T,1e-10)
        results["T"].append(float(T))
        for ic in ic_list:
            if stop_flag[0]: break
            lat = XYLattice(Lx, Ly, Lz, J=J, A=A)
            if ic == "ordered":   lat.set_ordered()
            else:                 lat.set_disordered()
            M_t = []
            for step in range(n_steps):
                lat.sweep(beta, delta=delta)
                m,_,_ = lat.magnetisation()
                M_t.append(m)
            key = f"T={T:.3f}_{ic}"
            results["M_t"][key] = M_t

            # Fit relaxation time: M(t) ~ M_inf + (M0-M_inf)*exp(-t/tau)
            t_arr = np.arange(n_steps, dtype=float)
            M_arr = np.array(M_t)
            try:
                M_inf = float(M_arr[-max(1,n_steps//10):].mean())
                M0    = float(M_arr[0])
                def exp_decay(t, tau, Mi): return Mi+(M0-Mi)*np.exp(-t/np.clip(tau,1e-3,1e9))
                popt,_ = curve_fit(exp_decay, t_arr, M_arr,
                                   p0=[n_steps/4, M_inf], maxfev=3000)
                tau = abs(float(popt[0]))
            except Exception:
                tau = float("nan")

            if ic == "ordered":    results["tau_ordered"].append(tau)
            elif ic == "disordered": results["tau_disordered"].append(tau)

            done += 1
            progress_cb(done/total*100)
            log_cb(f"  Relax | T={T:.3f} ic={ic:10s}  tau={tau:.3f}  M_final={M_t[-1]:.4f}")

    return results

# ─────────────────────────────────────────────────────────────────────────────
#  STUDY B — CRITICAL SLOWING DOWN
# ─────────────────────────────────────────────────────────────────────────────
def run_critical_slowing(params, log_cb, progress_cb, stop_flag):
    """
    Measure autocorrelation time τ(T) near Tc.
    τ ~ |T-Tc|^{-zν}  →  extract dynamic exponent z.
    Autocorrelation: C(t) = [<m(0)m(t)> - <m>²] / [<m²> - <m>²]
    τ = ∫_0^∞ C(t) dt   (integrated autocorrelation time)
    """
    J  = params["J"]; A = params["A"]
    Lx = params["Lx"]; Ly = params["Ly"]; Lz = params["Lz"]
    Tc = params["Tc_estimate"]
    dT = params["dT_range"]
    n_T = params["n_T_csd"]
    n_eq  = params["n_eq_csd"]
    n_run = params["n_run_csd"]
    delta = params["delta"]

    T_vals = np.concatenate([
        np.linspace(max(0.1, Tc-dT), Tc-0.02, n_T//2),
        np.linspace(Tc+0.02, Tc+dT, n_T//2)
    ])
    results = {"T":[], "tau_int":[], "tau_exp":[]}

    for i,T in enumerate(T_vals):
        if stop_flag[0]: break
        beta = 1.0/max(T,1e-10)
        lat  = XYLattice(Lx,Ly,Lz,J=J,A=A)
        # Equilibrate near T
        for _ in range(n_eq): lat.sweep(beta,delta=delta)

        # Collect time series of m
        m_ts = []
        for _ in range(n_run):
            lat.sweep(beta,delta=delta)
            m,_,_ = lat.magnetisation()
            m_ts.append(m)
        m_ts = np.array(m_ts)
        m_mean = m_ts.mean(); m_var = m_ts.var()
        if m_var < 1e-10: m_var = 1e-10

        # Normalised autocorrelation function
        max_lag = min(n_run//2, 200)
        C = np.array([np.mean((m_ts[:n_run-l]-m_mean)*(m_ts[l:]-m_mean))/m_var
                      for l in range(max_lag)])
        # Integrated autocorrelation time (Madras-Sokal)
        tau_int = 0.5 + float(np.sum(C[1:]))
        # Exponential fit: C(t) ~ exp(-t/tau_exp)
        try:
            pos = C > 0.05
            if np.sum(pos) >= 4:
                t_fit = np.arange(max_lag)[pos].astype(float)
                popt,_ = curve_fit(lambda t,tau: np.exp(-t/np.clip(tau,1e-3,1e6)),
                                   t_fit, C[pos], p0=[10.], maxfev=2000)
                tau_exp = abs(float(popt[0]))
            else:
                tau_exp = float("nan")
        except Exception:
            tau_exp = float("nan")

        results["T"].append(float(T))
        results["tau_int"].append(float(tau_int))
        results["tau_exp"].append(float(tau_exp))
        progress_cb((i+1)/len(T_vals)*100)
        log_cb(f"  CSD   | T={T:.4f}  τ_int={tau_int:.3f}  τ_exp={tau_exp:.3f}")

    # Fit τ ~ |T-Tc|^{-zν}
    T_arr   = np.array(results["T"])
    tau_arr = np.array(results["tau_int"])
    finite  = np.isfinite(tau_arr) & (tau_arr > 0.5)
    znu = None
    if np.sum(finite) >= 4:
        try:
            eps = np.abs(T_arr[finite] - Tc)
            eps = np.clip(eps,1e-4,None)
            log_tau = np.log(tau_arr[finite])
            log_eps = np.log(eps)
            znu = float(-np.polyfit(log_eps, log_tau, 1)[0])
        except Exception:
            pass
    results["znu"]  = znu
    results["Tc"]   = Tc
    return results

# ─────────────────────────────────────────────────────────────────────────────
#  STUDY C — QUENCH DYNAMICS
# ─────────────────────────────────────────────────────────────────────────────
def run_quench(params, log_cb, progress_cb, stop_flag):
    """
    1. Equilibrate at T_high > Tc  (disordered state).
    2. Instantaneous quench to T_low < Tc.
    3. Track M(t), L(t) [domain size], corr. length.
    L(t) ~ t^{1/z_d}  →  extract growth exponent 1/z_d.
    """
    J  = params["J"]; A = params["A"]
    Lx = params["Lx"]; Ly = params["Ly"]; Lz = params["Lz"]
    T_high  = params["T_high"]
    T_lows  = params["T_lows"]           # list of quench targets
    n_eq    = params["n_eq_quench"]
    n_steps = params["n_steps_quench"]
    delta   = params["delta"]

    results = {}
    total   = len(T_lows)
    for qi, T_low in enumerate(T_lows):
        if stop_flag[0]: break
        beta_high = 1.0/max(T_high,1e-10)
        beta_low  = 1.0/max(T_low ,1e-10)

        # Phase 1: equilibrate at T_high
        lat = XYLattice(Lx,Ly,Lz,J=J,A=A)
        lat.set_disordered()
        for _ in range(n_eq):
            lat.sweep(beta_high,delta=delta)

        # Phase 2: quench + track
        M_t=[]; L_t=[]; V_t=[]
        for step in range(n_steps):
            if stop_flag[0]: break
            lat.sweep(beta_low, delta=delta)
            m,_,_ = lat.magnetisation()
            L     = lat.domain_size()
            vp,vm = lat.vortex_count()
            M_t.append(m); L_t.append(L); V_t.append(vp+vm)
            if (step+1)%50==0:
                log_cb(f"  Quench| T_low={T_low:.3f}  t={step+1:4d}  M={m:.4f}  L={L:.3f}")

        # Fit L(t) ~ t^alpha in late-time regime
        t_arr = np.arange(1, n_steps+1, dtype=float)
        L_arr = np.array(L_t)
        alpha = None
        try:
            t_half = t_arr[n_steps//3:]
            L_half = L_arr[n_steps//3:]
            pos    = L_half > 0.5
            if np.sum(pos) >= 6:
                popt,_ = curve_fit(lambda t,a,c: c*t**a,
                                   t_half[pos], L_half[pos], p0=[0.5, 1.0], maxfev=2000)
                alpha = float(popt[0])
        except Exception:
            pass

        results[f"T_low={T_low:.3f}"] = {
            "M_t": M_t, "L_t": L_t, "V_t": V_t,
            "t":   list(range(n_steps)), "alpha": alpha
        }
        progress_cb((qi+1)/total*100)
        log_cb(f"  Quench| T_low={T_low:.3f}  Growth exponent 1/z = {alpha}")

    return results

# ─────────────────────────────────────────────────────────────────────────────
#  STUDY D — AGING / TWO-TIME CORRELATIONS
# ─────────────────────────────────────────────────────────────────────────────
def run_aging(params, log_cb, progress_cb, stop_flag):
    """
    After quench to T_low, measure two-time correlation:
    C(t, t_w) = (1/N) Σ_i <S_i(t_w) · S_i(t)>
    Aging: C depends on both t and t_w (not just t - t_w).
    """
    J  = params["J"]; A = params["A"]
    Lx = params["Lx"]; Ly = params["Ly"]; Lz = params["Lz"]
    T_high  = params["T_high"]
    T_low   = params["T_aging"]
    t_w_vals= params["t_w_vals"]         # waiting times
    t_max   = params["t_max_aging"]
    n_eq    = params["n_eq_aging"]
    delta   = params["delta"]

    results = {"t_w": t_w_vals, "C_t_tw": {}, "T_low": T_low}
    beta_h  = 1.0/max(T_high,1e-10)
    beta_l  = 1.0/max(T_low ,1e-10)

    total = len(t_w_vals)
    for wi, t_w in enumerate(t_w_vals):
        if stop_flag[0]: break
        # Start fresh: equilibrate at T_high
        lat = XYLattice(Lx,Ly,Lz,J=J,A=A)
        lat.set_disordered()
        for _ in range(n_eq): lat.sweep(beta_h,delta=delta)

        # Quench: evolve to t_w at T_low
        for _ in range(t_w): lat.sweep(beta_l,delta=delta)
        snap_w = lat.theta.copy()          # snapshot at t_w

        # Continue evolving; measure C(t, t_w) for t > t_w
        C_vals=[]; t_vals=[]
        for t in range(1, t_max+1):
            lat.sweep(beta_l,delta=delta)
            # C(t,tw) = (1/N) Σ_i cos(θ_i(t) - θ_i(t_w))
            dth = lat.theta - snap_w
            c_val = float(np.mean(np.cos(dth)))
            C_vals.append(c_val); t_vals.append(t_w+t)
            if t%50==0:
                log_cb(f"  Aging | t_w={t_w:4d}  t={t_w+t:5d}  C={c_val:.4f}")

        results["C_t_tw"][f"t_w={t_w}"] = {"t": t_vals, "C": C_vals}
        progress_cb((wi+1)/total*100)

    return results

# ─────────────────────────────────────────────────────────────────────────────
#  STUDY E — DYNAMIC PHASE TRANSITION
# ─────────────────────────────────────────────────────────────────────────────
def run_dpt(params, log_cb, progress_cb, stop_flag):
    """
    Apply h(t) = h0 sin(ω t).
    Dynamic order parameter: Q = (ω/2π) ∮ M(t) dt  over one period.
    Measure Q vs T, h0, ω.
    Hysteresis loop area A_hys = -∮ M dh.
    Dynamic Tc: temperature where <|Q|> vanishes.
    """
    J  = params["J"]; A_aniso = params["A"]
    Lx = params["Lx"]; Ly = params["Ly"]; Lz = params["Lz"]
    h0      = params["h0"]
    omega   = params["omega"]
    T_vals  = np.linspace(params["T_dpt_min"], params["T_dpt_max"], params["n_T_dpt"])
    n_eq    = params["n_eq_dpt"]
    n_cycles= params["n_cycles_dpt"]
    delta   = params["delta"]

    period    = int(2*np.pi/max(omega,1e-6))
    steps_per_cycle = max(period, 20)

    results = {"T":[],"Q":[],"Q_std":[],"A_hys":[],"M_loop":{},"h_loop":{}}

    total=len(T_vals)
    for ti,T in enumerate(T_vals):
        if stop_flag[0]: break
        beta=1.0/max(T,1e-10)
        lat=XYLattice(Lx,Ly,Lz,J=J,A=A_aniso)
        # Equilibrate with field off
        for _ in range(n_eq): lat.sweep(beta,delta=delta)

        Q_cycles=[]; M_full=[]; h_full=[]
        t_global=0
        for cyc in range(n_cycles):
            M_cyc=[]; h_cyc=[]
            Q_val=0.0
            for step in range(steps_per_cycle):
                h_t = h0*np.sin(omega*t_global)
                lat.sweep(beta,delta=delta,h_field=h_t)
                m,_,_ = lat.magnetisation()
                M_cyc.append(m); h_cyc.append(h_t)
                Q_val += m
                t_global+=1
            Q_val /= steps_per_cycle
            Q_cycles.append(Q_val)
            M_full.extend(M_cyc); h_full.extend(h_cyc)

        Q_mean  = float(np.mean(np.abs(Q_cycles)))
        Q_std   = float(np.std(Q_cycles))
        # Hysteresis area: A = -∮ M dh
        M_arr=np.array(M_full); h_arr=np.array(h_full)
        A_hys = float(abs(np.trapz(M_arr, h_arr)))

        # Store one representative loop (last cycle)
        nc=min(steps_per_cycle,len(M_full))
        results["T"].append(float(T))
        results["Q"].append(Q_mean)
        results["Q_std"].append(Q_std)
        results["A_hys"].append(A_hys)
        results["M_loop"][f"T={T:.3f}"]=M_full[-nc:]
        results["h_loop"][f"T={T:.3f}"]=h_full[-nc:]

        progress_cb((ti+1)/total*100)
        log_cb(f"  DPT   | T={T:.3f}  Q={Q_mean:.4f}±{Q_std:.4f}  A_hys={A_hys:.4f}")

    # Dynamic Tc: midpoint of Q drop
    Q_arr=np.array(results["Q"])
    if len(Q_arr)>3:
        mid=float(Q_arr.max()+Q_arr.min())/2
        idx=np.argmin(np.abs(Q_arr-mid))
        results["Tc_dynamic"]=float(T_vals[idx]) if idx<len(T_vals) else None
    else:
        results["Tc_dynamic"]=None
    return results

# ─────────────────────────────────────────────────────────────────────────────
#  SAVE RESULTS TO TXT
# ─────────────────────────────────────────────────────────────────────────────
def save_txt(study_label, data, cif_data, params, outdir):
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"XY_NonEq_{study_label}_{ts}.txt"
    path = os.path.join(outdir, name)
    lines=[]
    w="="*70
    lines+=[w,f"  NON-EQUILIBRIUM XY FERROMAGNET — {study_label}",
            f"  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",w,""]
    lines+=["CRYSTAL (CIF)",
            f"  Formula     : {cif_data.get('formula','?')}",
            f"  Space group : {cif_data.get('space_group','?')}",
            f"  a={cif_data['a']:.4f}Å  b={cif_data['b']:.4f}Å  c={cif_data['c']:.4f}Å",""]
    lines+=["SIMULATION PARAMETERS"]
    for k,v in params.items():
        if k not in ("M_t","L_t","t","C_t_tw","M_loop","h_loop"):
            lines.append(f"  {str(k):25s}: {v}")
    lines+=["","RESULTS","─"*70]

    # Per-study data dump
    if study_label=="RELAXATION":
        lines.append("  T          tau_ordered   tau_disordered")
        for i,T in enumerate(data["T"]):
            to = data["tau_ordered"][i]  if i<len(data["tau_ordered"])  else "N/A"
            td = data["tau_disordered"][i] if i<len(data["tau_disordered"]) else "N/A"
            lines.append(f"  {T:.4f}   {to if isinstance(to,str) else f'{to:.4f}':12s}"
                         f"   {td if isinstance(td,str) else f'{td:.4f}'}")
        lines+=["","  M(t) TRACES"]
        for key,M in data["M_t"].items():
            lines.append(f"  [{key}]  len={len(M)}")
            lines.append("  t   M")
            for i,m in enumerate(M): lines.append(f"  {i}  {m:.6f}")

    elif study_label=="CRITICAL_SLOWING_DOWN":
        znu=data.get("znu")
        lines.append(f"  Tc estimate: {data['Tc']:.4f}")
        lines.append(f"  Dynamic exponent zν: {znu:.4f}" if znu else "  zν: (fit failed)")
        lines+=["","  T          tau_int      tau_exp"]
        for i in range(len(data["T"])):
            lines.append(f"  {data['T'][i]:.4f}  {data['tau_int'][i]:.4f}      "
                         f"{data['tau_exp'][i]:.4f}")

    elif study_label=="QUENCH_DYNAMICS":
        for key,res in data.items():
            lines.append(f"\n  [{key}]  growth exponent 1/z = {res['alpha']}")
            lines.append("  t   M       L       Vortices")
            for i in range(len(res["t"])):
                lines.append(f"  {res['t'][i]:4d}  {res['M_t'][i]:.4f}  "
                             f"{res['L_t'][i]:.4f}  {res['V_t'][i]}")

    elif study_label=="AGING":
        lines.append(f"  T_low = {data['T_low']}")
        for tw_key,cres in data["C_t_tw"].items():
            lines.append(f"\n  [{tw_key}]")
            lines.append("  t      C(t,tw)")
            for t,c in zip(cres["t"],cres["C"]): lines.append(f"  {t:5d}  {c:.6f}")

    elif study_label=="DPT":
        Tc_d=data.get("Tc_dynamic")
        lines.append(f"  Dynamic Tc ≈ {Tc_d:.4f}" if Tc_d else "  Dynamic Tc: (N/A)")
        lines+=["","  T          Q           Q_std       A_hys"]
        for i in range(len(data["T"])):
            lines.append(f"  {data['T'][i]:.4f}   {data['Q'][i]:.6f}  "
                         f"{data['Q_std'][i]:.6f}  {data['A_hys'][i]:.6f}")

    lines+=[""]+[w,"END OF FILE",w]
    with open(path,"w",encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path

# ─────────────────────────────────────────────────────────────────────────────
#  PLOTTING HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _style_ax(ax):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=TEXT_COL, labelsize=8)
    for sp in ax.spines.values(): sp.set_color("#334155")
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.title.set_color(TEXT_COL)

def _fig(nrows, ncols, title, figsize=(16,10)):
    plt.style.use("dark_background")
    fig = plt.figure(figsize=figsize, facecolor=DARK_BG)
    fig.suptitle(title, fontsize=14, color=TEXT_COL, fontweight="bold", y=0.98)
    return fig

# A — Relaxation
def plot_relaxation(data, params):
    fig = _fig(1,2,"Relaxation Dynamics — Anisotropic XY Ferromagnet",(16,10))
    gs  = gridspec.GridSpec(2,2,figure=fig,hspace=0.45,wspace=0.35,
                            left=0.08,right=0.97,top=0.92,bottom=0.08)
    ax_M   = fig.add_subplot(gs[0,:])   # M(t) traces
    ax_tau = fig.add_subplot(gs[1,0])   # τ vs T
    ax_log = fig.add_subplot(gs[1,1])   # log-log M(t) near T

    for ax in [ax_M,ax_tau,ax_log]: _style_ax(ax)

    T_vals = data["T"]
    ic_seen = set()
    ci = 0
    # Group M_t traces
    for key,M in data["M_t"].items():
        parts = key.split("_")
        T_str = parts[0]; ic="ordered" if "ordered" in key else "disordered"
        T_num = float(T_str.replace("T=",""))
        color = COLORS[ci%len(COLORS)]
        ls    = "-" if ic=="ordered" else "--"
        lbl   = f"T={T_num:.2f} ({ic})" if key not in ic_seen else None
        t_arr = np.arange(len(M))
        ax_M.plot(t_arr, M, color=color, ls=ls, lw=1.2, label=lbl, alpha=0.85)
        # Log-log plot for the last two T values
        if ci >= max(0,len(data["M_t"])-4):
            M_arr=np.array(M)
            pos=M_arr>0
            if np.sum(pos)>5:
                ax_log.loglog(t_arr[pos]+1, M_arr[pos],
                              color=color, ls=ls, lw=1.2, alpha=0.8,
                              label=f"T={T_num:.2f} ({ic})")
        ic_seen.add(key); ci+=1

    ax_M.set_xlabel("MC Steps (sweeps)"); ax_M.set_ylabel("Magnetisation M(t)")
    ax_M.set_title("M(t) — Ordered (─) & Disordered (--) Initial States")
    ax_M.legend(fontsize=7, ncol=2, loc="best")

    # τ vs T
    T_arr=np.array(T_vals)
    if data["tau_ordered"]:
        tau_o=np.array(data["tau_ordered"])
        fin=np.isfinite(tau_o)
        if np.sum(fin)>1:
            ax_tau.semilogy(T_arr[fin],tau_o[fin],color=COLORS[0],lw=1.8,
                            marker="o",ms=5,label="τ (ordered IC)")
    if data["tau_disordered"]:
        tau_d=np.array(data["tau_disordered"])
        fin=np.isfinite(tau_d)
        if np.sum(fin)>1:
            ax_tau.semilogy(T_arr[fin],tau_d[fin],color=COLORS[1],lw=1.8,
                            marker="s",ms=5,ls="--",label="τ (disordered IC)")
    ax_tau.set_xlabel("Temperature T/J"); ax_tau.set_ylabel("Relaxation time τ")
    ax_tau.set_title("Relaxation Time vs Temperature")
    ax_tau.legend(fontsize=8)

    ax_log.set_xlabel("MC Steps (log)"); ax_log.set_ylabel("M(t) (log)")
    ax_log.set_title("M(t) Log-Log (power-law check)")
    ax_log.legend(fontsize=7)
    return fig

# B — Critical slowing down
def plot_csd(data, params):
    fig = _fig(1,2,"Critical Slowing Down — Anisotropic XY Ferromagnet",(16,9))
    gs  = gridspec.GridSpec(1,2,figure=fig,hspace=0.4,wspace=0.35,
                            left=0.08,right=0.97,top=0.90,bottom=0.10)
    ax_tau = fig.add_subplot(gs[0,0])
    ax_log = fig.add_subplot(gs[0,1])
    for ax in [ax_tau,ax_log]: _style_ax(ax)

    T_arr   = np.array(data["T"])
    tau_int = np.array(data["tau_int"])
    tau_exp = np.array(data["tau_exp"])
    Tc      = data["Tc"]
    znu     = data.get("znu")

    fin_i=np.isfinite(tau_int)&(tau_int>0)
    fin_e=np.isfinite(tau_exp)&(tau_exp>0)

    ax_tau.semilogy(T_arr[fin_i],tau_int[fin_i],color=COLORS[0],lw=1.8,
                    marker="o",ms=5,label="τ_int (integrated)")
    if np.sum(fin_e)>1:
        ax_tau.semilogy(T_arr[fin_e],tau_exp[fin_e],color=COLORS[1],lw=1.8,
                        marker="s",ms=5,ls="--",label="τ_exp (exponential fit)")
    ax_tau.axvline(Tc,color="#F06292",lw=1.2,ls="--",label=f"Tc={Tc:.3f}")
    ax_tau.set_xlabel("T / J"); ax_tau.set_ylabel("Autocorrelation time τ")
    ax_tau.set_title("Critical Slowing Down: τ(T)")
    ax_tau.legend(fontsize=8)

    # Log-log: τ vs |T-Tc|
    eps=np.abs(T_arr[fin_i]-Tc)
    eps=np.clip(eps,1e-4,None)
    ax_log.loglog(eps,tau_int[fin_i],color=COLORS[0],lw=1.8,marker="o",ms=5,
                  label="τ_int")
    if znu is not None and np.sum(fin_i)>2:
        eps_fit=np.logspace(np.log10(eps.min()),np.log10(eps.max()),100)
        tau_fit=tau_int[fin_i].max()*(eps_fit/eps.min())**(-znu)
        ax_log.loglog(eps_fit,tau_fit,color="#FFB74D",lw=1.5,ls="--",
                      label=f"fit: zν={znu:.3f}")
    ax_log.set_xlabel("|T - Tc|"); ax_log.set_ylabel("τ")
    ax_log.set_title(f"τ ~ |T-Tc|^{{-zν}}  →  zν = {znu:.3f}" if znu else "Power-law fit")
    ax_log.legend(fontsize=8)
    return fig

# C — Quench
def plot_quench(data, params):
    fig = _fig(2,2,"Quench Dynamics — Anisotropic XY Ferromagnet",(16,12))
    gs  = gridspec.GridSpec(2,2,figure=fig,hspace=0.42,wspace=0.35,
                            left=0.08,right=0.97,top=0.92,bottom=0.08)
    ax_M  = fig.add_subplot(gs[0,0])
    ax_L  = fig.add_subplot(gs[0,1])
    ax_LL = fig.add_subplot(gs[1,0])   # log-log L(t)
    ax_V  = fig.add_subplot(gs[1,1])   # vortex count
    for ax in [ax_M,ax_L,ax_LL,ax_V]: _style_ax(ax)

    for ci,(key,res) in enumerate(data.items()):
        color=COLORS[ci%len(COLORS)]
        t=np.array(res["t"])+1   # start from 1 for log-log
        M=np.array(res["M_t"])
        L=np.array(res["L_t"])
        V=np.array(res["V_t"])
        alpha=res["alpha"]
        lbl=f"{key} (1/z={alpha:.3f})" if alpha else key

        ax_M.plot(t,M,color=color,lw=1.5,label=key)
        ax_L.plot(t,L,color=color,lw=1.5,label=lbl)
        ax_V.plot(t,V,color=color,lw=1.5,label=key)

        # Log-log L vs t
        pos=L>0.5
        if np.sum(pos)>5:
            ax_LL.loglog(t[pos],L[pos],color=color,lw=1.5,label=lbl,alpha=0.8)
            if alpha is not None:
                t_fit=np.logspace(np.log10(t[pos].min()),np.log10(t[pos].max()),100)
                L0=L[pos][0]/t[pos][0]**alpha
                ax_LL.loglog(t_fit,L0*t_fit**alpha,color=color,ls="--",lw=1.2,alpha=0.6)

    ax_M.set_xlabel("MC Steps"); ax_M.set_ylabel("M(t)")
    ax_M.set_title("Magnetisation Growth After Quench"); ax_M.legend(fontsize=7)
    ax_L.set_xlabel("MC Steps"); ax_L.set_ylabel("Domain Size L(t)")
    ax_L.set_title("Domain Growth L(t) ~ t^{1/z}"); ax_L.legend(fontsize=7)
    ax_LL.set_xlabel("t (log)"); ax_LL.set_ylabel("L(t) (log)")
    ax_LL.set_title("Log-Log Domain Growth (power-law fit)"); ax_LL.legend(fontsize=7)
    ax_V.set_xlabel("MC Steps"); ax_V.set_ylabel("Vortex count")
    ax_V.set_title("Vortex Annihilation After Quench"); ax_V.legend(fontsize=7)
    return fig

# D — Aging
def plot_aging(data, params):
    fig = _fig(1,2,"Aging / Two-Time Correlations — Anisotropic XY Ferromagnet",(16,8))
    gs  = gridspec.GridSpec(1,2,figure=fig,hspace=0.4,wspace=0.35,
                            left=0.08,right=0.97,top=0.90,bottom=0.10)
    ax_C   = fig.add_subplot(gs[0,0])
    ax_scl = fig.add_subplot(gs[0,1])
    for ax in [ax_C,ax_scl]: _style_ax(ax)

    t_w_vals=data["t_w"]
    for ci,(tw_key,cres) in enumerate(data["C_t_tw"].items()):
        color=COLORS[ci%len(COLORS)]
        t=np.array(cres["t"]); C=np.array(cres["C"])
        t_w=t_w_vals[ci] if ci<len(t_w_vals) else 0
        ax_C.plot(t,C,color=color,lw=1.5,label=tw_key,alpha=0.85)
        # Scaled: C vs (t-t_w)/t_w
        tau=(t-t_w)/max(t_w,1)
        pos=tau>0
        if np.sum(pos)>2:
            ax_scl.plot(tau[pos],C[pos],color=color,lw=1.5,label=tw_key,alpha=0.85)

    ax_C.set_xlabel("t (total time)"); ax_C.set_ylabel("C(t, t_w)")
    ax_C.set_title(f"Two-Time Correlation (T_low={data['T_low']:.3f})")
    ax_C.legend(fontsize=8)
    ax_scl.set_xlabel("(t − t_w) / t_w  (scaled)"); ax_scl.set_ylabel("C(t, t_w)")
    ax_scl.set_title("Aging Scaling: C vs (t−t_w)/t_w")
    ax_scl.legend(fontsize=8)
    return fig

# E — DPT
def plot_dpt(data, params):
    fig = _fig(2,2,"Dynamic Phase Transition — Anisotropic XY Ferromagnet",(16,12))
    gs  = gridspec.GridSpec(2,2,figure=fig,hspace=0.42,wspace=0.38,
                            left=0.08,right=0.97,top=0.92,bottom=0.08)
    ax_Q    = fig.add_subplot(gs[0,0])  # Q vs T
    ax_A    = fig.add_subplot(gs[0,1])  # A_hys vs T
    ax_loop = fig.add_subplot(gs[1,0])  # hysteresis loops
    ax_Q2   = fig.add_subplot(gs[1,1])  # Q² ~ (Tc-T) near Tc

    for ax in [ax_Q,ax_A,ax_loop,ax_Q2]: _style_ax(ax)

    T_arr = np.array(data["T"])
    Q_arr = np.array(data["Q"])
    A_arr = np.array(data["A_hys"])
    Tc_d  = data.get("Tc_dynamic")

    ax_Q.plot(T_arr,Q_arr,color=COLORS[0],lw=2,marker="o",ms=4,label="|Q|")
    ax_Q.fill_between(T_arr,np.array(data["Q"])-np.array(data["Q_std"]),
                       np.array(data["Q"])+np.array(data["Q_std"]),
                       color=COLORS[0],alpha=0.2)
    if Tc_d: ax_Q.axvline(Tc_d,color="#F06292",ls="--",lw=1.2,label=f"Tc_d≈{Tc_d:.3f}")
    ax_Q.set_xlabel("T / J"); ax_Q.set_ylabel("Dynamic order param |Q|")
    ax_Q.set_title("Dynamic Order Parameter vs T"); ax_Q.legend(fontsize=8)

    ax_A.plot(T_arr,A_arr,color=COLORS[1],lw=2,marker="s",ms=4,label="Hysteresis area")
    if Tc_d: ax_A.axvline(Tc_d,color="#F06292",ls="--",lw=1.2)
    ax_A.set_xlabel("T / J"); ax_A.set_ylabel("Hysteresis Area ∮ M dh")
    ax_A.set_title("Hysteresis Loop Area vs T"); ax_A.legend(fontsize=8)

    # Hysteresis loops at 3 representative T
    T_keys=list(data["M_loop"].keys())
    sel_idx=[0,len(T_keys)//2,len(T_keys)-1] if len(T_keys)>=3 else list(range(len(T_keys)))
    for ci,idx in enumerate(sel_idx):
        if idx>=len(T_keys): continue
        key=T_keys[idx]
        M_lp=np.array(data["M_loop"][key])
        h_lp=np.array(data["h_loop"][key])
        ax_loop.plot(h_lp,M_lp,color=COLORS[ci%len(COLORS)],lw=1.3,
                     label=key,alpha=0.85)
    ax_loop.set_xlabel("h(t) = h₀ sin(ωt)"); ax_loop.set_ylabel("M(t)")
    ax_loop.set_title("Hysteresis Loops M(h)"); ax_loop.legend(fontsize=8)

    # Q² vs (T - Tc_d) near dynamic Tc
    if Tc_d is not None:
        mask=T_arr<Tc_d
        eps_arr=Tc_d-T_arr[mask]
        Q2_arr =Q_arr[mask]**2
        ax_Q2.plot(eps_arr,Q2_arr,color=COLORS[2],lw=1.8,marker="D",ms=4,
                   label="|Q|²  (T < Tc_d)")
        try:
            pos=(eps_arr>0.01)
            if np.sum(pos)>=3:
                popt,_=curve_fit(lambda x,b,c: c*x**b,eps_arr[pos],Q2_arr[pos],
                                 p0=[1.,1.],maxfev=2000)
                x_fit=np.linspace(eps_arr[pos].min(),eps_arr[pos].max(),100)
                ax_Q2.plot(x_fit,popt[1]*x_fit**popt[0],color="#FFB74D",ls="--",lw=1.5,
                           label=f"fit: β_d={popt[0]:.3f}")
        except Exception:
            pass
    ax_Q2.set_xlabel("Tc_d − T"); ax_Q2.set_ylabel("|Q|²")
    ax_Q2.set_title("Order Parameter Scaling Near Dynamic Tc")
    ax_Q2.legend(fontsize=8)
    return fig

# ─────────────────────────────────────────────────────────────────────────────
#  DEPENDENCY CHECK
# ─────────────────────────────────────────────────────────────────────────────
def check_dependencies():
    missing=[]
    for lib in ["numpy","matplotlib","scipy"]:
        try: __import__(lib)
        except ImportError: missing.append(lib)
    return missing

# ─────────────────────────────────────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────────────────────────────────────
class NonEqApp:
    def __init__(self, cif_file=None):
        missing=check_dependencies()
        if missing:
            r=tk.Tk(); r.withdraw()
            messagebox.showerror("Missing Libraries",
                "The following libraries are missing and must be installed:\n\n"
                +"\n".join(f"  • {m}" for m in missing)
                +"\n\nRun:  pip install "+" ".join(missing)
                +"\n\nThen restart the application.")
            r.destroy(); sys.exit(1)

        self.cif_file  = cif_file
        self.cif_data  = {}
        self.results   = {}
        self.stop_flag = [False]
        self._current_figs = {}

        self.root = tk.Tk()
        self.root.title("Non-Equilibrium Response — Anisotropic XY Ferromagnet")
        self.root.geometry("1300x920")
        self.root.configure(bg=DARK_BG)

        self._apply_style()
        self._build_ui()
        if cif_file and os.path.exists(cif_file):
            self._load_cif(cif_file)
        self.root.mainloop()

    # ── ttk style ─────────────────────────────────────────────────────────
    def _apply_style(self):
        s=ttk.Style()
        s.theme_use("clam")
        s.configure("TButton",   font=("Segoe UI",10,"bold"),padding=8,
                     background="#1E90FF",foreground="white")
        s.configure("TLabel",    background=DARK_BG,foreground=TEXT_COL,
                     font=("Segoe UI",10))
        s.configure("TFrame",    background=DARK_BG)
        s.configure("TNotebook", background=DARK_BG)
        s.configure("TNotebook.Tab",background=PANEL_BG,foreground=TEXT_COL,
                     font=("Segoe UI",10,"bold"),padding=[12,5])
        s.configure("TLabelframe",  background=DARK_BG)
        s.configure("TLabelframe.Label",background=DARK_BG,foreground="#60A5FA",
                     font=("Segoe UI",10,"bold"))
        s.configure("TCheckbutton", background=DARK_BG,foreground=TEXT_COL)
        s.configure("TCombobox",    fieldbackground="#1E2937",foreground="#CBD5E1")

    # ── Top-level layout ──────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr=tk.Frame(self.root,bg=PANEL_BG,height=90)
        hdr.pack(fill="x"); hdr.pack_propagate(False)
        tk.Label(hdr,text="ANISOTROPIC XY FERROMAGNET  —  NON-EQUILIBRIUM SIMULATION",
                 font=("Segoe UI",17,"bold"),bg=PANEL_BG,fg="#60A5FA").pack(pady=8)
        res_txt=(f"Backend: {'CUDA GPU' if RESOURCES['cuda'] else 'CPU'}  |  "
                 f"Cores: {RESOURCES['n_cpu']}  |  Numba: {RESOURCES['numba']}")
        tk.Label(hdr,text=res_txt,font=("Segoe UI",9),bg=PANEL_BG,fg="#94A3B8").pack()

        # Outer notebook: Setup | per-study tabs
        self.nb=ttk.Notebook(self.root)
        self.nb.pack(fill="both",expand=True,padx=10,pady=6)

        self.tab_setup=ttk.Frame(self.nb); self.nb.add(self.tab_setup,text="  Setup  ")
        self.tab_log  =ttk.Frame(self.nb); self.nb.add(self.tab_log,  text="  Log  ")
        self.tab_A    =ttk.Frame(self.nb); self.nb.add(self.tab_A,    text="  A: Relaxation  ")
        self.tab_B    =ttk.Frame(self.nb); self.nb.add(self.tab_B,    text="  B: Crit. Slowing  ")
        self.tab_C    =ttk.Frame(self.nb); self.nb.add(self.tab_C,    text="  C: Quench  ")
        self.tab_D    =ttk.Frame(self.nb); self.nb.add(self.tab_D,    text="  D: Aging  ")
        self.tab_E    =ttk.Frame(self.nb); self.nb.add(self.tab_E,    text="  E: DPT  ")

        self._build_setup()
        self._build_log()
        for tab,letter in [(self.tab_A,"A"),(self.tab_B,"B"),(self.tab_C,"C"),
                           (self.tab_D,"D"),(self.tab_E,"E")]:
            self._build_result_tab(tab, letter)

    # ── Setup tab ─────────────────────────────────────────────────────────
    def _build_setup(self):
        canvas=tk.Canvas(self.tab_setup,bg=DARK_BG,highlightthickness=0)
        sb=ttk.Scrollbar(self.tab_setup,orient="vertical",command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right",fill="y"); canvas.pack(side="left",fill="both",expand=True)
        inner=tk.Frame(canvas,bg=DARK_BG)
        wid=canvas.create_window((0,0),window=inner,anchor="nw")
        inner.bind("<Configure>",lambda e:canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",lambda e:canvas.itemconfig(wid,width=e.width))

        def sec(title,pady=(12,4)):
            f=tk.LabelFrame(inner,text=f"  {title}  ",bg=DARK_BG,fg="#60A5FA",
                             font=("Segoe UI",10,"bold"),bd=1,relief="groove")
            f.pack(fill="x",padx=20,pady=pady); return f

        def row(parent,label,var,tip="",w=12):
            fr=tk.Frame(parent,bg=DARK_BG); fr.pack(fill="x",padx=10,pady=3)
            tk.Label(fr,text=label,bg=DARK_BG,fg=TEXT_COL,font=("Segoe UI",10),
                     width=30,anchor="w").pack(side="left")
            ent=tk.Entry(fr,textvariable=var,width=w,bg="#1E2937",fg="#CBD5E1",
                         insertbackground="white",font=("Consolas",10))
            ent.pack(side="left",padx=4)
            if tip: tk.Label(fr,text=tip,bg=DARK_BG,fg="#64748B",
                             font=("Segoe UI",9)).pack(side="left",padx=5)

        # CIF
        cf=sec("Crystal File (CIF)")
        fr=tk.Frame(cf,bg=DARK_BG); fr.pack(fill="x",padx=10,pady=6)
        self.v_cif=tk.StringVar(value=self.cif_file or "No CIF loaded")
        tk.Label(fr,text="CIF File:",bg=DARK_BG,fg=TEXT_COL,width=12,anchor="w").pack(side="left")
        tk.Entry(fr,textvariable=self.v_cif,width=52,bg="#1E2937",fg="#CBD5E1",
                 font=("Consolas",9)).pack(side="left",padx=4)
        ttk.Button(fr,text="Browse",command=self._browse_cif,width=10).pack(side="left",padx=4)
        self.cif_info=tk.Text(cf,height=5,bg="#1E2937",fg="#94A3B8",
                               font=("Consolas",9),state="disabled")
        self.cif_info.pack(fill="x",padx=10,pady=(4,8))

        # Lattice
        lf=sec("Supercell")
        self.v_Lx=tk.IntVar(value=20); self.v_Ly=tk.IntVar(value=20)
        self.v_Lz=tk.IntVar(value=1)
        row(lf,"Lx:",self.v_Lx,"unit cells"); row(lf,"Ly:",self.v_Ly)
        row(lf,"Lz:",self.v_Lz,"1=2D,  >1=3D")

        # Physics
        phf=sec("Physical Parameters")
        self.v_J=tk.DoubleVar(value=1.0); self.v_A=tk.DoubleVar(value=1.0)
        self.v_delta=tk.DoubleVar(value=0.5)
        row(phf,"Exchange J:",self.v_J,"in units of k_B (sets energy scale)")
        row(phf,"Anisotropy A:",self.v_A,"1.0=XY  0.0=Ising  in-between=anisotropic")
        row(phf,"Step size δ:",self.v_delta,"proposal angle ∈(−δπ,+δπ) ≈0.5 recommended")

        # Studies to run
        sf=sec("Select Studies to Run")
        self.chk_vars={}
        for letter,name in [("A","Relaxation Dynamics"),
                             ("B","Critical Slowing Down"),
                             ("C","Quench Dynamics"),
                             ("D","Aging / Two-time Correlations"),
                             ("E","Dynamic Phase Transition")]:
            v=tk.BooleanVar(value=True)
            self.chk_vars[letter]=v
            tk.Checkbutton(sf,text=f"Study {letter}: {name}",variable=v,
                           bg=DARK_BG,fg=TEXT_COL,selectcolor="#1E2937",
                           font=("Segoe UI",10)).pack(anchor="w",padx=12,pady=2)

        # Study-A params
        af=sec("A — Relaxation Parameters")
        self.v_T_rmin=tk.DoubleVar(value=0.5); self.v_T_rmax=tk.DoubleVar(value=2.5)
        self.v_n_T_r =tk.IntVar(value=6);      self.v_n_steps_r=tk.IntVar(value=300)
        self.v_ic_ord=tk.BooleanVar(value=True); self.v_ic_dis=tk.BooleanVar(value=True)
        row(af,"T_min:",self.v_T_rmin); row(af,"T_max:",self.v_T_rmax)
        row(af,"N_T points:",self.v_n_T_r); row(af,"Steps per T:",self.v_n_steps_r)
        fr2=tk.Frame(af,bg=DARK_BG); fr2.pack(anchor="w",padx=10,pady=3)
        tk.Label(fr2,text="Initial conditions:",bg=DARK_BG,fg=TEXT_COL,
                 font=("Segoe UI",10),width=20,anchor="w").pack(side="left")
        tk.Checkbutton(fr2,text="Ordered",variable=self.v_ic_ord,bg=DARK_BG,fg=TEXT_COL,
                       selectcolor="#1E2937").pack(side="left",padx=6)
        tk.Checkbutton(fr2,text="Disordered",variable=self.v_ic_dis,bg=DARK_BG,fg=TEXT_COL,
                       selectcolor="#1E2937").pack(side="left",padx=6)

        # Study-B params
        bf=sec("B — Critical Slowing Down Parameters")
        self.v_Tc=tk.DoubleVar(value=0.89); self.v_dT=tk.DoubleVar(value=0.4)
        self.v_n_T_b=tk.IntVar(value=12); self.v_n_eq_b=tk.IntVar(value=300)
        self.v_n_run_b=tk.IntVar(value=500)
        row(bf,"Tc estimate:",self.v_Tc,"from equilibrium run or literature")
        row(bf,"ΔT range:",self.v_dT,"scan Tc±ΔT")
        row(bf,"N_T points:",self.v_n_T_b); row(bf,"Equilibration:",self.v_n_eq_b)
        row(bf,"Measurement steps:",self.v_n_run_b)

        # Study-C params
        cf2=sec("C — Quench Dynamics Parameters")
        self.v_T_high=tk.DoubleVar(value=3.0)
        self.v_T_lows=tk.StringVar(value="0.3,0.6,1.0")
        self.v_n_eq_q=tk.IntVar(value=300); self.v_n_steps_q=tk.IntVar(value=500)
        row(cf2,"T_high (pre-quench):",self.v_T_high)
        row(cf2,"T_low values (csv):",self.v_T_lows,"e.g. 0.3,0.6,1.0")
        row(cf2,"Equilibration at T_high:",self.v_n_eq_q)
        row(cf2,"Post-quench steps:",self.v_n_steps_q)

        # Study-D params
        df=sec("D — Aging Parameters")
        self.v_T_aging=tk.DoubleVar(value=0.5)
        self.v_tw_vals=tk.StringVar(value="10,50,100,200")
        self.v_t_max_ag=tk.IntVar(value=400); self.v_n_eq_ag=tk.IntVar(value=200)
        row(df,"T_low (after quench):",self.v_T_aging)
        row(df,"Waiting times t_w (csv):",self.v_tw_vals,"e.g. 10,50,100,200")
        row(df,"t_max (measure up to):",self.v_t_max_ag)
        row(df,"Equilibration at T_high:",self.v_n_eq_ag)

        # Study-E params
        ef=sec("E — Dynamic Phase Transition Parameters")
        self.v_h0=tk.DoubleVar(value=0.5); self.v_omega=tk.DoubleVar(value=0.1)
        self.v_T_dmin=tk.DoubleVar(value=0.3); self.v_T_dmax=tk.DoubleVar(value=2.0)
        self.v_n_T_d=tk.IntVar(value=12); self.v_n_eq_d=tk.IntVar(value=300)
        self.v_n_cyc=tk.IntVar(value=5)
        row(ef,"h₀ (field amplitude):",self.v_h0)
        row(ef,"ω (angular frequency):",self.v_omega,"period = 2π/ω steps")
        row(ef,"T_min:",self.v_T_dmin); row(ef,"T_max:",self.v_T_dmax)
        row(ef,"N_T points:",self.v_n_T_d); row(ef,"Equilibration:",self.v_n_eq_d)
        row(ef,"N cycles (measure):",self.v_n_cyc)

        # Output dir
        outf=sec("Output Directory")
        fr3=tk.Frame(outf,bg=DARK_BG); fr3.pack(fill="x",padx=10,pady=6)
        default_out=os.path.dirname(self.cif_file) if self.cif_file else os.getcwd()
        self.v_outdir=tk.StringVar(value=default_out)
        tk.Label(fr3,text="Save to:",bg=DARK_BG,fg=TEXT_COL,width=12,anchor="w").pack(side="left")
        tk.Entry(fr3,textvariable=self.v_outdir,width=52,bg="#1E2937",fg="#CBD5E1",
                 font=("Consolas",9)).pack(side="left",padx=4)
        ttk.Button(fr3,text="Browse",command=self._browse_out,width=10).pack(side="left")

        # Run/Stop
        btnf=tk.Frame(inner,bg=DARK_BG); btnf.pack(pady=16)
        self.btn_run=ttk.Button(btnf,text="▶  RUN SELECTED STUDIES",
                                command=self._run,width=28)
        self.btn_run.pack(side="left",padx=10)
        self.btn_stop=ttk.Button(btnf,text="■  STOP",command=self._stop,
                                 width=14,state="disabled")
        self.btn_stop.pack(side="left",padx=10)

        self.prog_var=tk.DoubleVar(value=0)
        ttk.Progressbar(inner,variable=self.prog_var,maximum=100,length=700
                        ).pack(pady=6)
        self.prog_lbl=tk.Label(inner,text="Ready.",bg=DARK_BG,fg="#94A3B8",
                               font=("Segoe UI",9))
        self.prog_lbl.pack()

    # ── Log tab ───────────────────────────────────────────────────────────
    def _build_log(self):
        fr=tk.Frame(self.tab_log,bg=DARK_BG); fr.pack(fill="both",expand=True)
        self.log_txt=tk.Text(fr,bg="#0A0E14",fg="#A8B8C8",font=("Consolas",9),
                              wrap="none",state="disabled")
        sb_y=ttk.Scrollbar(fr,orient="vertical",command=self.log_txt.yview)
        sb_x=ttk.Scrollbar(fr,orient="horizontal",command=self.log_txt.xview)
        self.log_txt.configure(yscrollcommand=sb_y.set,xscrollcommand=sb_x.set)
        sb_y.pack(side="right",fill="y"); sb_x.pack(side="bottom",fill="x")
        self.log_txt.pack(fill="both",expand=True)

    # ── Per-study result tabs ─────────────────────────────────────────────
    def _build_result_tab(self, tab, letter):
        container=tk.Frame(tab,bg=DARK_BG)
        container.pack(fill="both",expand=True)
        setattr(self,f"plot_container_{letter}",container)
        btnf=tk.Frame(tab,bg=DARK_BG); btnf.pack(pady=6)
        ttk.Button(btnf,text="Save Figure",
                   command=lambda l=letter:self._save_fig(l),width=16).pack(side="left",padx=8)
        ttk.Button(btnf,text="Refresh",
                   command=lambda l=letter:self._redraw(l),width=12).pack(side="left",padx=8)

    # ── Actions ───────────────────────────────────────────────────────────
    def _browse_cif(self):
        p=filedialog.askopenfilename(filetypes=[("CIF","*.cif")])
        if p: self.v_cif.set(p); self._load_cif(p)

    def _browse_out(self):
        d=filedialog.askdirectory()
        if d: self.v_outdir.set(d)

    def _load_cif(self, path):
        self.cif_file=path; self.cif_data=parse_cif(path)
        info=(f"Formula  : {self.cif_data.get('formula','?')}\n"
              f"SpGrp    : {self.cif_data.get('space_group','?')}\n"
              f"a={self.cif_data['a']:.4f}Å  b={self.cif_data['b']:.4f}Å  "
              f"c={self.cif_data['c']:.4f}Å\n"
              f"Volume   : {self.cif_data['volume']:.4f}Å³\n"
              f"J_est    : {self.cif_data['J_estimate']:.4f}")
        self.cif_info.config(state="normal")
        self.cif_info.delete(1.0,"end"); self.cif_info.insert("end",info)
        self.cif_info.config(state="disabled")
        self.v_J.set(round(self.cif_data["J_estimate"],4))
        self._log(f"CIF loaded: {os.path.basename(path)}")

    def _log(self,msg):
        def _do():
            self.log_txt.config(state="normal")
            self.log_txt.insert("end",msg+"\n"); self.log_txt.see("end")
            self.log_txt.config(state="disabled")
        self.root.after(0,_do)

    def _progress(self,pct,study=""):
        def _do():
            self.prog_var.set(pct)
            self.prog_lbl.config(text=f"[{study}] {pct:.1f}%  "
                                 +("Done!" if pct>=99.9 else "Running…"))
        self.root.after(0,_do)

    def _collect_params(self):
        # Parse T_lows and t_w_vals from csv strings
        try:
            T_lows=[float(x.strip()) for x in self.v_T_lows.get().split(",") if x.strip()]
        except Exception:
            T_lows=[0.5]
        try:
            t_ws=[int(x.strip()) for x in self.v_tw_vals.get().split(",") if x.strip()]
        except Exception:
            t_ws=[50]
        ics=[]
        if self.v_ic_ord.get(): ics.append("ordered")
        if self.v_ic_dis.get(): ics.append("disordered")
        if not ics: ics=["ordered"]

        return {
            "J":self.v_J.get(), "A":self.v_A.get(),
            "Lx":self.v_Lx.get(), "Ly":self.v_Ly.get(), "Lz":self.v_Lz.get(),
            "delta":self.v_delta.get(),
            # A
            "T_relax_min":self.v_T_rmin.get(),"T_relax_max":self.v_T_rmax.get(),
            "n_T_relax":self.v_n_T_r.get(),"n_steps_relax":self.v_n_steps_r.get(),
            "init_conditions":ics,
            # B
            "Tc_estimate":self.v_Tc.get(),"dT_range":self.v_dT.get(),
            "n_T_csd":self.v_n_T_b.get(),"n_eq_csd":self.v_n_eq_b.get(),
            "n_run_csd":self.v_n_run_b.get(),
            # C
            "T_high":self.v_T_high.get(),"T_lows":T_lows,
            "n_eq_quench":self.v_n_eq_q.get(),"n_steps_quench":self.v_n_steps_q.get(),
            # D
            "T_aging":self.v_T_aging.get(),"t_w_vals":t_ws,
            "t_max_aging":self.v_t_max_ag.get(),"n_eq_aging":self.v_n_eq_ag.get(),
            # E
            "h0":self.v_h0.get(),"omega":self.v_omega.get(),
            "T_dpt_min":self.v_T_dmin.get(),"T_dpt_max":self.v_T_dmax.get(),
            "n_T_dpt":self.v_n_T_d.get(),"n_eq_dpt":self.v_n_eq_d.get(),
            "n_cycles_dpt":self.v_n_cyc.get(),
        }

    def _run(self):
        if not self.cif_file or not os.path.exists(self.cif_file):
            messagebox.showwarning("No CIF","Please load a CIF file first."); return
        self.stop_flag=[False]
        self.btn_run.config(state="disabled"); self.btn_stop.config(state="normal")
        params=self._collect_params()
        studies={l:self.chk_vars[l].get() for l in "ABCDE"}
        self.sim_params=params
        t=threading.Thread(target=self._sim_thread,
                           args=(params,studies),daemon=True)
        t.start()

    def _stop(self):
        self.stop_flag[0]=True
        self.btn_run.config(state="normal"); self.btn_stop.config(state="disabled")
        self._log("\n[Stopped by user]")

    def _sim_thread(self, params, studies):
        outdir=self.v_outdir.get(); os.makedirs(outdir,exist_ok=True)

        if studies.get("A") and not self.stop_flag[0]:
            self._log("\n══ Study A: Relaxation Dynamics ══")
            res=run_relaxation(params,self._log,
                               lambda p:self._progress(p,"A"),self.stop_flag)
            self.results["A"]=res
            p=save_txt("RELAXATION",res,self.cif_data,params,outdir)
            self._log(f"✔ Saved → {p}")
            self.root.after(0,lambda:self._redraw("A"))

        if studies.get("B") and not self.stop_flag[0]:
            self._log("\n══ Study B: Critical Slowing Down ══")
            res=run_critical_slowing(params,self._log,
                                     lambda p:self._progress(p,"B"),self.stop_flag)
            self.results["B"]=res
            p=save_txt("CRITICAL_SLOWING_DOWN",res,self.cif_data,params,outdir)
            self._log(f"✔ Saved → {p}")
            self._log(f"   → Dynamic exponent zν = {res.get('znu')}")
            self.root.after(0,lambda:self._redraw("B"))

        if studies.get("C") and not self.stop_flag[0]:
            self._log("\n══ Study C: Quench Dynamics ══")
            res=run_quench(params,self._log,
                           lambda p:self._progress(p,"C"),self.stop_flag)
            self.results["C"]=res
            p=save_txt("QUENCH_DYNAMICS",res,self.cif_data,params,outdir)
            self._log(f"✔ Saved → {p}")
            self.root.after(0,lambda:self._redraw("C"))

        if studies.get("D") and not self.stop_flag[0]:
            self._log("\n══ Study D: Aging ══")
            res=run_aging(params,self._log,
                          lambda p:self._progress(p,"D"),self.stop_flag)
            self.results["D"]=res
            p=save_txt("AGING",res,self.cif_data,params,outdir)
            self._log(f"✔ Saved → {p}")
            self.root.after(0,lambda:self._redraw("D"))

        if studies.get("E") and not self.stop_flag[0]:
            self._log("\n══ Study E: Dynamic Phase Transition ══")
            res=run_dpt(params,self._log,
                        lambda p:self._progress(p,"E"),self.stop_flag)
            self.results["E"]=res
            p=save_txt("DPT",res,self.cif_data,params,outdir)
            self._log(f"✔ Saved → {p}")
            self._log(f"   → Dynamic Tc ≈ {res.get('Tc_dynamic')}")
            self.root.after(0,lambda:self._redraw("E"))

        def _done():
            self.btn_run.config(state="normal"); self.btn_stop.config(state="disabled")
            self._progress(100,"DONE")
            self._log("\n✔ All selected studies complete.")
        self.root.after(0,_done)

    def _redraw(self, letter):
        if letter not in self.results: return
        container=getattr(self,f"plot_container_{letter}")
        for w in container.winfo_children(): w.destroy()
        try:
            res=self.results[letter]
            p=self.sim_params
            fig_fn={"A":plot_relaxation,"B":plot_csd,
                    "C":plot_quench,"D":plot_aging,"E":plot_dpt}[letter]
            fig=fig_fn(res,p)
            self._current_figs[letter]=fig
            canvas=FigureCanvasTkAgg(fig,master=container)
            canvas.draw()
            tb=NavigationToolbar2Tk(canvas,container); tb.update()
            canvas.get_tk_widget().pack(fill="both",expand=True)
        except Exception as e:
            self._log(f"Plot error [{letter}]: {e}")

    def _save_fig(self, letter):
        if letter not in self._current_figs:
            messagebox.showinfo("No Plot","Run the study first."); return
        path=filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG","*.png"),("PDF","*.pdf"),("SVG","*.svg")])
        if path:
            self._current_figs[letter].savefig(path,dpi=200,
                bbox_inches="tight",facecolor=DARK_BG)
            self._log(f"Figure saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def launch(cif_file=None):
    NonEqApp(cif_file=cif_file)

if __name__=="__main__":
    cif=sys.argv[1] if len(sys.argv)>1 else None
    launch(cif)