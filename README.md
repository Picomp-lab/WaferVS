# MAESTRO-CS

MAESTRO-CS 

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

MAESTRO-CS/
│
├── examples/ # Example configurations and mapping results(TODO)
├── scripts/ # Utility scripts for evaluation and plotting(TODO)
├── src/ # Main simulation source code
│ ├── retrieval/ # Core retrieval logic
│ ├── waferllm/ # Neural network from WaferLLM
│ ├── faiss_build.py #Build the dataset from Wikipie corpus
│ ├── run_sim.sh # Main entry script to run the simulator
│ └── ...
├── benchmarks/ # Predefined benchmark networks
├── out/ # Default output directory for simulation results
├── requirement.txt # Environment setup and dependency scripts
├── clean.sh # Clean the intermediate documents
└── README.md

## Install Dependencies
- Install the Cerebras SDK following [text](https://sdk.cerebras.net0/installation-guide)

- pip install -r requirements.txt



## Quick Start
- git clone 
- cd MAESTRO-CS
- bash src/run_sim.sh


The default script runs the baseline configuration using:


16*24 PE mesh


You can change parameters in:

configs/config.json