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

## Environment Setup
- Install the Cerebras SDK following [link](https://sdk.cerebras.net/installation-guide)

- pip install -r requirements.txt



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