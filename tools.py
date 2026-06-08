import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import sys
import os

class DarkMode:
    def __init__(self, root):
        self.root = root
        self.dark_mode = False
        self.style = ttk.Style()

    def toggle_dark_mode(self):
        self.dark_mode = not self.dark_mode
        if self.dark_mode:
            self.root.configure(bg='#1E1E1E')
            self.style.configure('TButton', background='#3A3A3A', foreground='white')
            self.style.configure('TLabel', background='#1E1E1E', foreground='white')
            self.style.configure('TFrame', background='#1E1E1E')
        else:
            self.root.configure(bg='#F5F5F5')
            self.style.configure('TButton', background='#E0E0E0', foreground='black')
            self.style.configure('TLabel', background='#F5F5F5', foreground='black')
            self.style.configure('TFrame', background='#F5F5F5')

def tools_window(cif_file=None):
    root = tk.Tk()
    root.title("Monte Carlo Simulation Tools")
    root.geometry("900x650")
    root.configure(bg='#F5F5F5')

    dark_mode = DarkMode(root)
    dark_var = tk.BooleanVar()
    dark_toggle = ttk.Checkbutton(root, text="🌙 Dark Mode", variable=dark_var, 
                                 command=dark_mode.toggle_dark_mode)
    dark_toggle.pack(pady=8, anchor='ne')

    tk.Label(root, text="Simulation Tools Hub", font=("Helvetica", 22, "bold"), 
            bg='#F5F5F5', fg='#1F4E79').pack(pady=20)

    if cif_file:
        tk.Label(root, text=f"Current Material: {os.path.basename(cif_file)}", 
                font=("Helvetica", 12), bg='#F5F5F5', fg='#006400').pack(pady=5)

    btn_frame = tk.Frame(root, bg='#F5F5F5')
    btn_frame.pack(pady=40)

    def open_tool(script_name, title):
        if cif_file:
            try:
                root.destroy()
                subprocess.run(["python", script_name, cif_file])
            except FileNotFoundError:
                messagebox.showerror("Error", f"{script_name} not found. Please create it.")
        else:
            messagebox.showwarning("Warning", "No CIF file loaded.")

    tool1_btn = ttk.Button(btn_frame, text="Tool 1: Basic Monte Carlo Simulation", 
                          command=lambda: open_tool("tool1.py", "Tool 1"), width=40)
    tool1_btn.pack(pady=12)

    tool2_btn = ttk.Button(btn_frame, text="Tool 2: Advanced Property Calculation", 
                          command=lambda: open_tool("tool2.py", "Tool 2"), width=40)
    tool2_btn.pack(pady=12)

    tk.Label(root, text="More tools will be added here...", 
            bg='#F5F5F5', font=("Helvetica", 10, "italic")).pack(pady=20)

    back_btn = ttk.Button(root, text="← Back to Main Menu", 
                         command=lambda: [root.destroy(), subprocess.run(["python", "main.py"])])
    back_btn.pack(pady=30)

    root.mainloop()

if __name__ == "__main__":
    cif_file = sys.argv[1] if len(sys.argv) > 1 else None
    tools_window(cif_file)