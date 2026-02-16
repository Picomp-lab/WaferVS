# MAESTRO-CS

MAESTRO-CS 

Current version:
the pq_scan file is updating, so it will not be execute

##  Table of Contents

- [Introduction](#introduction)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Quick Start](#quick-start)
- [Config](#configuration)
- [Benchmarks](#benchmarks)


---

##  Introduction

MAESTRO-CS extends the original retrieval framework,  
providing deeper integration with **Cerebras System** and PE-level control.  


## Repository Structure
```
MAESTRO-CS/
- examples/                     # Example configurations and mapping results (TODO)
- scripts/                      # Utility scripts for evaluation and plotting (TODO)
- src/
    - sim                          # Main simulation source code for sim
        - retrieval/                # Core retrieval logic
        - waferllm/                 # Neural network from WaferLLM
        - faiss_build.py            # Build the dataset from Wikipie corpus
        - run_sim.sh                # Main entry script to run the simulator in sequence 
        - run_sim_v2.sh             # Main entry script to run the simulator in pipeline 
    - wse3                      # Main simulation source code for real hardware
    - ...                       # Other core source files
- benchmarks/                   # Predefined benchmark networks
- out/                          # Default output directory for simulation results
- requirement.txt               # Environment setup and dependency list
- clean.sh                      # Script to clean intermediate documents
- README.md                     # Repository documentation and usage guide
```

## PE Layout Design (Sim)
The simulator maps the full PE grid into contiguous row bands (Y axis) for each stage.
This layout is defined by `config/config.json` and applied in `src/sim/layout.csl`.

**Default layout (from config/config.json):**
- Grid size: **WIDTH × HEIGHT = 8 × 60**
- Row bands (top → bottom):
  - **Embedding:** rows 0–3 (`rows_embedding = 4`)
  - **IVF-Selector:** rows 4–11 (`rows_selection = 8`)
  - **LUT build:** rows 12–43 (`rows_lut = 32`)
  - **PQ Scan / Retrieval:** rows 44–59 (`rows_retrieval = 16`)

**Stage placement logic (layout.csl):**
- `py < rows_embed` → embedding PEs
- `rows_embed ≤ py < rows_embed + rows_selector` → selector PEs
- `rows_embed + rows_selector ≤ py < rows_embed + rows_selector + rows_lut` → LUT PEs
- `rows_embed + rows_selector + rows_lut ≤ py < rows_embed + rows_selector + rows_lut + rows_retrieval` → scan PEs

If you change any of `width`, `height`, `rows_*` in `config/config.json`,
the PE layout bands will update accordingly at compile time via `layout.csl`.

## Environment Setup
- Install the Cerebras SDK following [link](https://sdk.cerebras.net/installation-guide)

- pip install -r requirements.txt

### ALCF Cerebras Quick Links
1. Login method for ALCF Cerebras node: [Getting Started](https://docs.alcf.anl.gov/ai-testbed/cerebras/getting-started/)
2. Run CSL code: [CSL Guide](https://docs.alcf.anl.gov/ai-testbed/cerebras/csl/)



## Quick Start
```
git clone 
cd MAESTRO-CS
bash src/sim/run_sim.sh
or
bash src/sim/run_sim_v2.sh
```


# Configuration
The default configuration :

```
PE mesh: 16 × 24 
```
You can change parameters in: configs/config.json
