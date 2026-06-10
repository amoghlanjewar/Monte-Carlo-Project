"""
tools.py — Monte Carlo Materials Simulator — Tool Hub
Launches equilibrium and non-equilibrium XY Ferromagnet simulations.
"""
import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import sys
import os

# ── theme constants (shared with both simulation tools) ─────────────────────
DARK_BG  = "#0F1117"
PANEL_BG = "#1A2533"
TEXT_COL = "#E0E0E0"

class DarkStyle:
    def __init__(self, root):
        s = ttk.Style()
        s.theme_use("clam")
        root.configure(bg=DARK_BG)
        s.configure("TButton",  font=("Segoe UI",11,"bold"), padding=12,
                    background="#1E90FF", foreground="white")
        s.configure("TLabel",   background=DARK_BG, foreground=TEXT_COL,
                    font=("Segoe UI",11))
        s.configure("TFrame",   background=DARK_BG)
        s.configure("Card.TFrame", background=PANEL_BG, relief="groove")


def tools_window(cif_file=None):
    root = tk.Tk()
    root.title("Monte Carlo Materials Simulator — Tool Hub")
    root.geometry("980x700")
    DarkStyle(root)

    # ── Header ──────────────────────────────────────────────────────────────
    hdr = tk.Frame(root, bg=PANEL_BG, height=120)
    hdr.pack(fill="x"); hdr.pack_propagate(False)
    tk.Label(hdr, text="MONTE CARLO",
             font=("Segoe UI",30,"bold"), bg=PANEL_BG, fg="#60A5FA").pack(pady=(18,0))
    tk.Label(hdr, text="MATERIALS SIMULATOR — TOOL HUB",
             font=("Segoe UI",14), bg=PANEL_BG, fg="#94A3B8").pack()

    # ── Loaded material banner ───────────────────────────────────────────────
    if cif_file:
        mat_fr = tk.Frame(root, bg="#0D2137", height=36)
        mat_fr.pack(fill="x"); mat_fr.pack_propagate(False)
        tk.Label(mat_fr,
                 text=f"  ◈  Loaded material: {os.path.basename(cif_file)}",
                 font=("Segoe UI",10,"bold"), bg="#0D2137", fg="#34D399"
                 ).pack(side="left", padx=18, pady=8)

    # ── Tool cards ──────────────────────────────────────────────────────────
    content = tk.Frame(root, bg=DARK_BG)
    content.pack(fill="both", expand=True, padx=40, pady=20)

    tk.Label(content, text="Available Simulation Tools",
             font=("Segoe UI",13,"bold"), bg=DARK_BG, fg=TEXT_COL).pack(pady=(0,16))

    # ── Helper: build a tool card ────────────────────────────────────────────
    def tool_card(parent, number, title, subtitle, description, script, btn_color):
        card = tk.Frame(parent, bg=PANEL_BG, bd=0, relief="flat")
        card.pack(fill="x", pady=10, ipady=12, ipadx=10)

        # Left accent bar
        bar = tk.Frame(card, bg=btn_color, width=5)
        bar.pack(side="left", fill="y", padx=(0,14))

        # Text block
        txt = tk.Frame(card, bg=PANEL_BG)
        txt.pack(side="left", fill="both", expand=True)
        tk.Label(txt, text=f"Tool {number}  ·  {title}",
                 font=("Segoe UI",12,"bold"), bg=PANEL_BG, fg="#60A5FA",
                 anchor="w").pack(fill="x")
        tk.Label(txt, text=subtitle,
                 font=("Segoe UI",10,"italic"), bg=PANEL_BG, fg="#94A3B8",
                 anchor="w").pack(fill="x")
        tk.Label(txt, text=description,
                 font=("Segoe UI",9), bg=PANEL_BG, fg="#CBD5E1",
                 anchor="w", justify="left", wraplength=620).pack(fill="x", pady=(6,0))

        # Launch button
        def launch(sc=script):
            if not cif_file:
                messagebox.showwarning("No CIF", "No CIF file loaded."); return
            script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), sc)
            if not os.path.exists(script_path):
                messagebox.showerror("Not Found",
                    f"{sc} not found in:\n{os.path.dirname(os.path.abspath(__file__))}")
                return
            try:
                subprocess.Popen([sys.executable, script_path, cif_file])
            except Exception as e:
                messagebox.showerror("Launch Error", str(e))

        btn = tk.Button(card, text=f"  Launch  ▶",
                        font=("Segoe UI",10,"bold"),
                        bg=btn_color, fg="white",
                        relief="flat", cursor="hand2",
                        activebackground="#1565C0", activeforeground="white",
                        padx=16, pady=8, command=launch)
        btn.pack(side="right", padx=18, pady=6)

    tool_card(
        content, "1",
        "Equilibrium Response of Anisotropic XY Ferromagnet",
        "Phase transitions · Critical phenomena · BKT physics",
        ("Simulates the equilibrium statistical mechanics of the anisotropic XY model "
         "on a supercell derived from your CIF structure. Computes magnetisation M(T), "
         "magnetic susceptibility χ(T), specific heat Cv(T), helicity modulus Υ(T), "
         "vortex density, spin correlation G(r), and critical exponents β, γ, ν. "
         "Supports anisotropy scans and finite-size analysis."),
        "xy_ferromagnet_equilibrium.py",
        "#1E90FF"
    )

    tool_card(
        content, "2",
        "Non-Equilibrium Response of Anisotropic XY Ferromagnet",
        "Relaxation · Critical slowing down · Quench · Aging · Dynamic phase transition",
        ("Comprehensive non-equilibrium Monte Carlo engine. "
         "A) Relaxation dynamics — M(t) from ordered/disordered states, extracts τ(T). "
         "B) Critical slowing down — autocorrelation time divergence, dynamic exponent zν. "
         "C) Quench dynamics — domain growth L(t)~t^{1/z} after T_high→T_low quench. "
         "D) Aging — two-time correlations C(t,tw) and FDT violations. "
         "E) Dynamic phase transition — hysteresis loops, dynamic order parameter Q(T), "
         "dynamic Tc under oscillating field h(t)=h₀sin(ωt)."),
        "xy_ferromagnet_nonequilibrium.py",
        "#10B981"
    )

    # ── Footer buttons ───────────────────────────────────────────────────────
    footer = tk.Frame(root, bg=DARK_BG)
    footer.pack(pady=12)

    def back():
        root.destroy()
        main_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")
        if os.path.exists(main_py):
            subprocess.Popen([sys.executable, main_py])

    tk.Button(footer, text="← Back to Main Menu",
              font=("Segoe UI",10), bg="#334155", fg=TEXT_COL,
              relief="flat", cursor="hand2",
              activebackground="#475569", activeforeground="white",
              padx=14, pady=8, command=back).pack(side="left", padx=10)

    tk.Label(footer,
             text="Amogh Lanjewar  ·  Advance Material Research Laboratory  ·  Dept. of Physics, Nagpur University",
             font=("Segoe UI",8), bg=DARK_BG, fg="#4B5563").pack(side="left", padx=20)

    root.mainloop()


if __name__ == "__main__":
    cif_file = sys.argv[1] if len(sys.argv) > 1 else None
    tools_window(cif_file)