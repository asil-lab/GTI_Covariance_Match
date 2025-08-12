# GTI_Covariance_Match

This repository contains the implementation of Graph Topology Identification Based on Covariance Matching



## 	TBD

- [ ] env setup
- [ ] code for general case
- [ ] citation of other code repo
- [ ] run all code



## Environment Setup

TBD





## Quick Start

To quickly familiarize yourself with our approach, please refer to the following notebook:

```
quick_start_covmatch.ipynb
```

It provides an overview of the core concepts and demonstrates the basic usage of our methods.

A Google Colab version is also available: [Open in Colab](https://colab.research.google.com/drive/1Yj932UFv5lU7WceqZ8KlS83U1jrqY4u6?usp=sharing)

---







## Full Experimental Reproduction

To completely reproduce the results presented in our paper, follow these steps:

### Undirected Graph Experiments

For undirected graph structure learning experiments, please refer to the notebooks associated with `exp0`:

- `exp0_*` notebooks contain the undirected graph learning implementations and experiments

### DAG Learning Experiments

For Directed Acyclic Graph (DAG) learning experiments, follow this workflow:

#### Step 1: Data Generation

First, generate the DAG datasets using:

```
notears-master/datagen.ipynb
```

This notebook will create the synthetic DAG data required for all subsequent experiments.

#### Step 2: Method Comparison

After data generation, run the following experiments to compare the three DAG learning methods:

1. **exp1**: Covariance matching method experiments
   - `exp4_*` files contain the covariance matching approach implementations
2. **exp2**: NOTEARS method experiments
   - `exp2_SEM_DAG_notears_1000.py` - Finite sample experiments (n=1000)
   - `exp2_SEM_DAG_notears_inf.py` - Infinite sample experiments
3. **exp3**: DAGMA method experiments  
   - `exp3_SEM_DAG_DAGMA_1000.py` - Finite sample experiments (n=1000)
   - `exp3_SEM_DAG_DAGMA_inf.py` - Infinite sample experiments
