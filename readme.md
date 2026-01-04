

# CNSD-Par Implementation

A Python implementation of the **CNSD-Par** (Container Network Isolation Scheme based on Behavioral Similarity) algorithm as described in the paper *"CNSD-Par: container network isolation scheme based on behavioral similarity"* by Xinfeng He and Ruifeng Miao (2025).

This repository simulates the process of grouping containers into security domains based on system call sequences, calculating domain purity, and simulating firewall policies between domains.

## Features

*   **Data Preprocessing Pipeline**: Converts raw system call sequences into `Cluster-doc` using sliding window techniques and integer mapping.
*   **N-HCluster Algorithm**: Implements the optimized Hierarchical Clustering algorithm that dynamically adjusts the distance threshold (`i`) based on a maximum network load limit (`M`).
*   **Security Domain Purity**: Calculates the custom purity metric ($P(A)$) defined in the paper, accounting for both impurity quantity and category loss ($\alpha$ and $\beta$ coefficients).
*   **Firewall Simulation**: Simulates the security domain grading strategy (Low/Medium/High) and the corresponding firewall trigger mechanisms (Traffic Monitoring, IDS).

## Requirements

*   Python 3.7+
*   NumPy
*   Pandas
*   Scikit-Learn

## Installation

1.  Clone this repository or save the code provided into a file named `cnsd_par.py`.
2.  Install the required dependencies:

```bash
pip install numpy pandas scikit-learn
```

## Usage

Run the main script to execute the simulation:

```bash
python cnsd_par.py
```

### Output Explanation

The script performs the following steps and prints the results:

1.  **Data Generation**: Creates mock system call sequences for 3 types of containers (Web, Database, Malicious).
2.  **Clustering**: Runs the N-HCluster algorithm. You will see the threshold iteration process until the number of clusters satisfies the limit `M`.
3.  **Purity Evaluation**: Outputs the calculated purity for each security domain and the overall average purity.
4.  **Firewall Logic**: Simulates access attempts between domains (e.g., Low -> High) and prints the triggered security actions.

## Algorithm Overview

### 1. Preprocessing
*   **Initial-doc**: Raw sequence of system calls.
*   **Cut-doc**: Sequences cut by a sliding window (Size=10, Step=5).
*   **Cluster-doc**: Mapped to integers and vectorized for clustering.

### 2. Clustering (N-HCluster)
The algorithm initializes a distance threshold `m=2`. If the number of resulting clusters `N` exceeds the network capacity `M`, the threshold is increased by `i=10` iteratively until `N <= M`.

### 3. Purity Calculation
Purity is calculated using the formula:
$$ P(A) = \sum \frac{P(A_i)}{m} $$
Where loss accounts for impurity count ($\alpha=0.7$) and impurity types ($\beta=0.3$).

### 4. Security Levels
*   **High**: Purity > 90%
*   **Medium**: 80% < Purity <= 90%
*   **Low**: Purity <= 80%

## Reference

*   **Paper**: CNSD-Par: container network isolation scheme based on behavioral similarity
*   **Authors**: Xinfeng He, Ruifeng Miao
*   **Journal**: The Journal of Supercomputing (2025)
*   **DOI**: [10.1007/s11227-025-07329-0](https://doi.org/10.1007/s11227-025-07329-0)

## License

This code is provided for educational and research purposes.