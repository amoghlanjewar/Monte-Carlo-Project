import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import sys

class ModernStyle:
    def __init__(self, root):
        self.root = root
        self.style = ttk.Style()
        self.apply_dark_theme()

    def apply_dark_theme(self):
        self.style.theme_use('clam')
        self.root.configure(bg='#0F1117')
        
        self.style.configure('TButton', 
                           font=('Segoe UI', 11, 'bold'),
                           padding=12,
                           background='#1E90FF',
                           foreground='white')
        
        self.style.configure('TLabel', 
                           background='#0F1117', 
                           foreground='#E0E0E0',
                           font=('Segoe UI', 11))
        
        self.style.configure('TFrame', background='#0F1117')
        self.style.configure('TLabelframe', background='#0F1117')
        self.style.configure('TLabelframe.Label', background='#0F1117', foreground='#E0E0E0')

def main_window():
    root = tk.Tk()
    root.title("Monte Carlo Materials Simulator")
    root.geometry("1000x720")
    root.configure(bg='#0F1117')

    style = ModernStyle(root)

    # Premium Header
    header = tk.Frame(root, bg='#1A2533', height=130)
    header.pack(fill='x')
    header.pack_propagate(False)

    tk.Label(header, text="MONTE CARLO", 
             font=("Segoe UI", 34, "bold"), 
             bg='#1A2533', fg='#60A5FA').pack(pady=(28, 0))
    tk.Label(header, text="MATERIALS SIMULATOR", 
             font=("Segoe UI", 18), 
             bg='#1A2533', fg='#94A3B8').pack()

    # Developer Info
    dev_info = tk.Label(root, text="Amogh Lanjewar • Advance Material Research Laboratory\n"
                                  "Department of Physics, Nagpur University",
                       font=("Segoe UI", 10), bg='#0F1117', fg='#64748B', justify="center")
    dev_info.pack(pady=18)

    # Main Content
    content = tk.Frame(root, bg='#0F1117')
    content.pack(pady=10, padx=50, fill='both', expand=True)

    desc = """Professional platform for Monte Carlo simulations of crystal structures using .cif files.

Features:
• Modern CIF structure analysis
• Multiple Monte Carlo simulation tools
• Real-time visualization with Matplotlib
• CSV data export for external plotting"""
    
    tk.Label(content, text=desc, font=("Segoe UI", 12), 
             bg='#0F1117', fg='#CBD5E1', justify="left", wraplength=720).pack(pady=35)

    # Action Buttons
    btn_frame = tk.Frame(content, bg='#0F1117')
    btn_frame.pack(pady=30)

    def open_cif_reader():
        try:
            root.destroy()
            subprocess.Popen([sys.executable, "cif_read.py"])
        except Exception as e:
            messagebox.showerror("Launch Error", str(e))

    start_btn = ttk.Button(btn_frame, text=" START NEW SIMULATION", 
                          command=open_cif_reader, width=32)
    start_btn.pack(pady=12, ipadx=20, ipady=10)

    exit_btn = ttk.Button(btn_frame, text="EXIT", command=root.quit, width=20)
    exit_btn.pack(pady=8)

    root.mainloop()

if __name__ == "__main__":
    main_window()