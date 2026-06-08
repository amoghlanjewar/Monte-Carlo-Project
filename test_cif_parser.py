#!/usr/bin/env python3
"""Test script to verify CIF parsing functionality"""

import os
import sys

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
        
        # Build formula from atom types
        if structure_data['atom_types']:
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

# Test with both files
test_files = ["For DFT/LMX.cif", "For DFT/Si.cif"]

for cif_file in test_files:
    print(f"\nTesting CIF parser with: {cif_file}")
    print("=" * 60)
    
    try:
        data = parse_cif_fallback(cif_file)
        print(f"✅ Successfully parsed {cif_file}")
        print(f"\nFormula: {data['formula']}")
        print(f"\nCell Parameters:")
        print(f"  a = {data['cell_params']['a']:.4f} Å")
        print(f"  b = {data['cell_params']['b']:.4f} Å")
        print(f"  c = {data['cell_params']['c']:.4f} Å")
        print(f"  α = {data['cell_params']['alpha']:.2f}°")
        print(f"  β = {data['cell_params']['beta']:.2f}°")
        print(f"  γ = {data['cell_params']['gamma']:.2f}°")
        print(f"\nVolume: {data['volume']:.4f} Ų")
        print(f"Number of atoms: {len(data['atoms'])}")
        print(f"Atom types: {data['atom_types']}")
        if data['atoms'] and len(data['atoms']) <= 5:
            print(f"\nAtom details:")
            for atom in data['atoms']:
                print(f"  {atom.get('label', '?')}: type={atom.get('type_symbol', '?')}, "
                      f"x={atom.get('fract_x', '?')}, y={atom.get('fract_y', '?')}, z={atom.get('fract_z', '?')}")
        elif data['atoms']:
            print(f"\nFirst 5 atoms:")
            for atom in data['atoms'][:5]:
                print(f"  {atom.get('label', '?')}: type={atom.get('type_symbol', '?')}, "
                      f"x={atom.get('fract_x', '?')}, y={atom.get('fract_y', '?')}, z={atom.get('fract_z', '?')}")
        print(f"Density: {data['density']:.4f} g/cm³")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
