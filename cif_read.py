import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import subprocess
import sys
import os
import time

# Safe installation with GUI feedback
def ensure_libraries():
    status_label.config(text="Checking required libraries...", fg="#FBBF24")
    root.update()
    try:
        import pymatgen
        status_label.config(text=" Libraries ready", fg="#34D399")
        root.update()
        time.sleep(0.6)
        return True
    except ImportError:
        status_label.config(text=" Installing pymatgen... (Please wait 15-60s)", fg="#FBBF24")
        root.update()
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pymatgen", "--quiet"], 
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            status_label.config(text=" pymatgen installed successfully!", fg="#34D399")
            root.update()
            time.sleep(1)
            return True
        except Exception as e:
            messagebox.showerror("Installation Error", f"Failed to install pymatgen:\n{str(e)}\n\nTry: pip install pymatgen")
            return False

# GUI Setup
root = tk.Tk()
root.title("CIF Structure Analyzer")
root.geometry("1180x860")
root.configure(bg='#0F1117')

status_label = tk.Label(root, text="Initializing...", font=("Segoe UI", 11), bg='#0F1117', fg='#94A3B8')
status_label.pack(pady=12)

# Install libraries
if not ensure_libraries():
    root.destroy()
    sys.exit(1)

from pymatgen.io.cif import CifParser

class ModernStyle:
    def __init__(self, root):
        self.root = root
        self.style = ttk.Style()
        self.apply_dark_theme()

    def apply_dark_theme(self):
        self.style.theme_use('clam')
        self.root.configure(bg='#0F1117')
        self.style.configure('TButton', font=('Segoe UI', 11, 'bold'), padding=12, background='#1E90FF', foreground='white')
        self.style.configure('TLabel', background='#0F1117', foreground='#E0E0E0', font=('Segoe UI', 11))
        self.style.configure('TFrame', background='#0F1117')

style = ModernStyle(root)
current_file = [None]

# Header
header = tk.Frame(root, bg='#1A2533', height=110)
header.pack(fill='x')
header.pack_propagate(False)
tk.Label(header, text="CIF STRUCTURE ANALYZER", 
         font=("Segoe UI", 26, "bold"), bg='#1A2533', fg='#60A5FA').pack(pady=30)

def parse_cif_fallback(filepath):
    """Parse CIF file manually to extract basic structure information."""
    structure_data = {
        'formula': 'Unknown',
        'cell_params': {'a': 0, 'b': 0, 'c': 0, 'alpha': 90, 'beta': 90, 'gamma': 90},
        'volume': 0,
        'atoms': [],
        'density': 0,
        'atom_types': {}
    }
    
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
        
        in_atom_loop = False
        atom_labels = []
        atom_label_index = -1
        type_symbol_index = -1
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            
            # Parse chemical formula (if available)
            if '_chemical_formula_sum' in stripped:
                try:
                    formula = stripped.split()[-1].strip("'\"")
                    structure_data['formula'] = formula
                except: pass
            
            # Parse cell parameters
            if stripped.startswith('_cell_length_a'):
                try:
                    structure_data['cell_params']['a'] = float(stripped.split()[-1].replace('(', '').replace(')', ''))
                except: pass
            elif stripped.startswith('_cell_length_b'):
                try:
                    structure_data['cell_params']['b'] = float(stripped.split()[-1].replace('(', '').replace(')', ''))
                except: pass
            elif stripped.startswith('_cell_length_c'):
                try:
                    structure_data['cell_params']['c'] = float(stripped.split()[-1].replace('(', '').replace(')', ''))
                except: pass
            elif stripped.startswith('_cell_angle_alpha'):
                try:
                    structure_data['cell_params']['alpha'] = float(stripped.split()[-1].replace('(', '').replace(')', ''))
                except: pass
            elif stripped.startswith('_cell_angle_beta'):
                try:
                    structure_data['cell_params']['beta'] = float(stripped.split()[-1].replace('(', '').replace(')', ''))
                except: pass
            elif stripped.startswith('_cell_angle_gamma'):
                try:
                    structure_data['cell_params']['gamma'] = float(stripped.split()[-1].replace('(', '').replace(')', ''))
                except: pass
            elif stripped.startswith('_cell_volume'):
                try:
                    structure_data['volume'] = float(stripped.split()[-1].replace('(', '').replace(')', ''))
                except: pass
            
            # Parse atom sites - handle both FullProf and Materials Project formats
            if 'loop_' in stripped:
                in_atom_loop = False
                atom_labels = []
                atom_label_index = -1
                type_symbol_index = -1
            elif stripped.startswith('_atom_site_'):
                in_atom_loop = True
                field_name = stripped.replace('_atom_site_', '')
                atom_labels.append(field_name)
                if field_name == 'label':
                    atom_label_index = len(atom_labels) - 1
                elif field_name == 'type_symbol':
                    type_symbol_index = len(atom_labels) - 1
            elif in_atom_loop and stripped and not stripped.startswith('_') and not stripped.startswith('#'):
                parts = line.split()  # Use original line to preserve spacing
                if len(parts) >= len(atom_labels) and len(atom_labels) > 0:
                    atom_info = dict(zip(atom_labels, parts))
                    structure_data['atoms'].append(atom_info)
                    
                    # Extract atom type symbol - handle both formats
                    symbol = None
                    if 'type_symbol' in atom_info:
                        symbol = atom_info['type_symbol'].strip()
                        # Remove oxidation state notation (e.g., "Si0+" -> "Si")
                        symbol = ''.join([c for c in symbol if c.isalpha()])
                    elif 'label' in atom_info:
                        # Fallback: extract element from label
                        label = atom_info['label'].strip()
                        symbol = ''.join([c for c in label if c.isalpha()])
                    
                    if symbol:
                        structure_data['atom_types'][symbol] = structure_data['atom_types'].get(symbol, 0) + 1
        
        # Build formula from atom types if not found in _chemical_formula_sum
        if structure_data['formula'] == 'Unknown' and structure_data['atom_types']:
            formula = ''.join([f"{el}{cnt}" if cnt > 1 else el 
                             for el, cnt in sorted(structure_data['atom_types'].items())])
            structure_data['formula'] = formula
        
        # Calculate density if possible (basic estimation)
        if structure_data['volume'] > 0 and structure_data['atoms']:
            total_mass = len(structure_data['atoms']) * 50  # rough estimate
            structure_data['density'] = total_mass / structure_data['volume'] * 1.66  # g/cm³
        
        return structure_data
    except Exception as e:
        raise Exception(f"Fallback parser error: {str(e)}")

def load_cif():
    path = filedialog.askopenfilename(filetypes=[("CIF Files", "*.cif"), ("All Files", "*.*")])
    if not path:
        return

    try:
        current_file[0] = path
        status_label.config(text=f" Loading {os.path.basename(path)}...", fg="#60A5FA")
        root.update()

        structure = None
        
        # Try pymatgen parser first with relaxed settings
        try:
            status_label.config(text=" Parsing with pymatgen...", fg="#60A5FA")
            root.update()
            parser = CifParser(path, occupancy_tolerance=1.5, site_tolerance=1e-3)
            
            # Try newer method first, fallback to older method
            try:
                structures = parser.parse_structures(primitive=False)
            except AttributeError:
                structures = parser.get_structures(primitive=False)
            
            if structures:
                structure = structures[0]
        except Exception as parse_err:
            status_label.config(text=" Using fallback parser...", fg="#FBBF24")
            root.update()
            structure = None

        # If pymatgen failed, use fallback
        if structure is None:
            structure = parse_cif_fallback(path)

        # Read raw content for preview
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            cif_content = f.read()

        viz_text.delete(1.0, tk.END)
        preview = cif_content[:2200] + ("\n... [truncated]" if len(cif_content) > 2200 else "")
        viz_text.insert(tk.END, preview)

        # Build properties
        info_text.delete(1.0, tk.END)
        info = f" Successfully Loaded: {os.path.basename(path)}\n\n"
        
        if isinstance(structure, dict):
            # Using fallback parser data
            info += f"Chemical Formula: {structure['formula']}\n"
            info += f"Atom Types: {structure['atom_types']}\n"
            info += f"Number of Atoms: {len(structure['atoms'])}\n\n"
            info += f"Cell Parameters:\n"
            info += f"  a = {structure['cell_params']['a']:.4f} Å, b = {structure['cell_params']['b']:.4f} Å, c = {structure['cell_params']['c']:.4f} Å\n"
            info += f"  α = {structure['cell_params']['alpha']:.2f}°, β = {structure['cell_params']['beta']:.2f}°, γ = {structure['cell_params']['gamma']:.2f}°\n"
            info += f"Unit Cell Volume: {structure['volume']:.4f} Å³\n"
            info += f"Estimated Density: {structure['density']:.4f} g/cm³\n\n"
            info += "Atom Coordinates:\n"
            for atom in structure['atoms']:
                info += f"  {atom.get('label', '?'):>4} ({atom.get('type_symbol', '?'):>2}) - "
                info += f"x={atom.get('fract_x', '?'):>8}, y={atom.get('fract_y', '?'):>8}, z={atom.get('fract_z', '?'):>8}\n"
            info += "\n(Using fallback parser - loaded successfully)\n"
        else:
            # Using pymatgen data
            try:
                info += f"Chemical Formula: {structure.formula}\n"
            except: pass
            
            try:
                info += f"Number of Sites: {len(structure)}\n"
            except: pass
            
            try:
                space_group = structure.get_space_group_info()[0]
                info += f"Space Group: {space_group}\n"
            except: 
                info += "Space Group: (unavailable)\n"
            
            try:
                info += f"Crystal System: {structure.crystal_system}\n"
            except:
                info += "Crystal System: (unavailable)\n"
            
            try:
                info += f"Unit Cell Volume: {structure.volume:.4f} Å³\n"
            except: pass
            
            try:
                info += f"Density: {structure.density:.4f} g/cm³\n"
            except: pass
            
            info += "\n"
            
            try:
                info += "Lattice Parameters:\n"
                info += f"  a = {structure.lattice.a:.4f} Å, b = {structure.lattice.b:.4f} Å, c = {structure.lattice.c:.4f} Å\n"
                info += f"  α = {structure.lattice.alpha:.2f}°, β = {structure.lattice.beta:.2f}°, γ = {structure.lattice.gamma:.2f}°\n\n"
            except:
                info += "Lattice Parameters: (unavailable)\n\n"
            
            try:
                info += "Composition:\n"
                for el, amt in structure.composition.as_dict().items():
                    info += f"  {el}: {amt}\n"
            except:
                info += "Composition: (unavailable)\n"

        info_text.insert(tk.END, info)
        status_label.config(text=" Structure loaded successfully!", fg="#34D399")

    except Exception as e:
        error_msg = str(e)
        messagebox.showerror("Load Error", f"Failed to load CIF file:\n{error_msg[:400]}\n\n"
                            "Ensure the file is a valid .cif file or try another file.")
        status_label.config(text=" Failed to load CIF", fg="#EF4444")

# Load Button
ttk.Button(root, text=" SELECT .CIF FILE", command=load_cif, width=35).pack(pady=18)

# Preview
tk.Label(root, text="CIF Content Preview", font=("Segoe UI", 14, "bold"), bg='#0F1117', fg='#E0E0E0').pack(anchor='w', padx=45, pady=(10,5))
viz_frame = tk.Frame(root, bg='#1A2533')
viz_frame.pack(fill='both', expand=True, padx=45, pady=8)
global viz_text
viz_text = tk.Text(viz_frame, height=13, bg='#1E2937', fg='#94A3B8', font=("Consolas", 10))
sc1 = ttk.Scrollbar(viz_frame, orient="vertical", command=viz_text.yview)
viz_text.configure(yscrollcommand=sc1.set)
viz_text.pack(side=tk.LEFT, fill='both', expand=True)
sc1.pack(side=tk.RIGHT, fill='y')

# Properties
tk.Label(root, text="Material Properties", font=("Segoe UI", 14, "bold"), bg='#0F1117', fg='#E0E0E0').pack(anchor='w', padx=45, pady=(20,5))
info_frame = tk.Frame(root, bg='#1A2533')
info_frame.pack(fill='both', expand=True, padx=45, pady=8)
global info_text
info_text = tk.Text(info_frame, height=16, bg='#1E2937', fg='#CBD5E1', font=("Consolas", 10))
sc2 = ttk.Scrollbar(info_frame, orient="vertical", command=info_text.yview)
info_text.configure(yscrollcommand=sc2.set)
info_text.pack(side=tk.LEFT, fill='both', expand=True)
sc2.pack(side=tk.RIGHT, fill='y')

def proceed():
    if current_file[0]:
        if messagebox.askyesno("Confirmation", "Proceed to Simulation Tools?"):
            root.destroy()
            subprocess.Popen([sys.executable, "tools.py", current_file[0]], cwd=os.path.dirname(os.path.abspath(__file__)))
    else:
        messagebox.showwarning("Warning", "Please load a valid CIF file first.")

ttk.Button(root, text=" PROCEED TO SIMULATION TOOLS", command=proceed, width=38).pack(pady=35)

root.mainloop()