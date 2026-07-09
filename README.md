# CrysMonte Simulator

**CrysMonte Simulator** is a desktop application for analyzing crystal structures from CIF (Crystallographic Information File) data and running Monte Carlo simulations on materials. Built with Python and Tkinter, it provides a modern, guided workflow from structure loading to simulation.

Developed by **Amogh Lanjewar** — Advance Material Research Laboratory, Department of Physics, Nagpur University.

---

## ✨ Features

- **CIF Structure Analyzer** — Load and parse `.cif` files (supports both standard Materials Project–style CIFs and FullProf-generated CIFs)
- **Robust Parsing** — Uses `pymatgen` for full structural analysis, with a built-in fallback parser for files that pymatgen can't handle
- **Structure Insights** — View chemical formula, space group, crystal system, lattice parameters, unit cell volume, density, and atomic coordinates
- **Simulation Tools Hub** — Launch multiple Monte Carlo simulation tools from a central dashboard
- **Real-Time Visualization** — Matplotlib-based plotting of simulation results
- **CSV Export** — Export simulation data for further analysis in external tools
- **Dark Mode UI** — Clean, modern dark-themed interface throughout

---

## 🗂️ Project Structure

```
CrysMonte-Simulator/
├── main.py              # Application entry point / landing screen
├── cif_read.py           # CIF Structure Analyzer window
├── tools.py               # Simulation Tools Hub
├── tool1.py                # Basic Monte Carlo Simulation (add your implementation)
├── tool2.py                # Advanced Property Calculation (add your implementation)
├── test_cif_parser.py    # Standalone test script for the CIF fallback parser
├── For DFT/                # Sample CIF files (La2Mo2O9, doped variants, Si, etc.)
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- `pip`

### Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/CrysMonte-Simulator.git
cd CrysMonte-Simulator
```

Required Python packages are installed automatically on first run (via `pip`), but you can install them manually ahead of time:

```bash
pip install pymatgen matplotlib numpy
```

### Running the Application

Launch the main application:

```bash
python main.py
```

From the main window, click **START NEW SIMULATION** to open the CIF Structure Analyzer, load a `.cif` file, and proceed to the Simulation Tools Hub.

---

## 🧪 Usage

1. **Launch** `main.py` to open the CrysMonte Simulator landing page.
2. **Load a CIF file** via the CIF Structure Analyzer.
3. **Review** the parsed structural properties: formula, space group, lattice parameters, atomic sites, and density.
4. **Proceed to Simulation Tools** to run Monte Carlo simulations on the loaded structure.
5. **Export results** to CSV for external plotting and analysis.

---

## 📄 Sample Data

The `For DFT/` directory includes example CIF files for the fast oxide-ion conductor family **La₂₋ₓRₓMo₂O₉** (R = Gd, etc.), along with a simple silicon (`Si.cif`) structure for testing the parser.

---

## 🛠️ Built With

- [Python](https://www.python.org/) — core application logic
- [Tkinter](https://docs.python.org/3/library/tkinter.html) — GUI framework
- [pymatgen](https://pymatgen.org/) — crystallographic structure parsing
- [Matplotlib](https://matplotlib.org/) — data visualization

---

## 📌 Notes

- If `pymatgen` fails to parse a CIF file (e.g., non-standard FullProf output), CrysMonte automatically falls back to a lightweight built-in parser that extracts cell parameters, atom sites, and composition directly from the raw CIF text.
- `test_cif_parser.py` can be run standalone to validate the fallback parser against sample files without launching the GUI.

---

## 📜 License

MIT License

Copyright (c) 2025 Amogh Lanjewar   

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

## 🙋 Author

**Amogh Lanjewar**
Advance Material Research Laboratory, Department of Physics, Nagpur University
