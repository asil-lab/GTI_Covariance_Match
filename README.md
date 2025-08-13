# GTI_Covariance_Match

This repository contains the implementation of Graph Topology Identification Based on Covariance Matching



## 	TBD

- [x] env setup
- [x] code for general case
- [ ] citation of other code repo
- [ ] run all code
- [x] document general case
- [ ] code real data
- [ ] put a bit experiment figure



## Quick Start

To quickly familiarize yourself with our approach, please refer to the following notebook:

```
quick_start_covmatch.ipynb
```

It provides an overview of the core concepts and demonstrates the basic usage of our methods.

A Google Colab version is also available: [Open in Colab](https://colab.research.google.com/drive/1Yj932UFv5lU7WceqZ8KlS83U1jrqY4u6?usp=sharing)

---





## Environment Setup

### 1. Create Conda Environment

Create a new conda environment with Python 3.9:

```bash
conda create -n covmatch python=3.9
conda activate covmatch
```

**Note**: Python 3.9 or higher versions are also supported, but versions below Python 3.8 are not recommended as they may cause issues when reproducing DAGMA experiments with larger node sizes.

### 2. Install Dependencies

Install the required packages using pip:

```bash
pip install -r requirements.txt
```

### 3. Solver Configuration

We use the MOSEK solver for undirected graph optimization problems. To use MOSEK, you need to obtain a license:

To apply for a MOSEK license (free for academic use), please follow the instructions at: https://docs.mosek.com/latest/licensing/quickstart.html#local

**Alternative**: If you cannot obtain a MOSEK license, you can use the SCIP solver instead, as shown in our [Colab notebook]((https://colab.research.google.com/drive/1Yj932UFv5lU7WceqZ8KlS83U1jrqY4u6?usp=sharing)).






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

1. **exp1**: Covariance matching method experiments for DAGs
   - `exp1_SEM_DAG_covmatch_1000.py` - Finite sample experiments (n=1000)
   - `exp1_SEM_DAG_covmatch_inf.py` - Infinite sample experiments
2. **exp2**: NOTEARS method experiments
   - `exp2_SEM_DAG_notears_1000_timeout.py` - Finite sample experiments (n=1000)
   - `exp2_SEM_DAG_notears_inf_timeout.py` - Infinite sample experiments
3. **exp3**: DAGMA method experiments  
   - `exp3_SEM_DAG_DAGMA_1000.py` - Finite sample experiments (n=1000)
   - `exp3_SEM_DAG_DAGMA_inf.py` - Infinite sample experiments

### General Directed Graph (with Cycles) Experiments

For learning general directed graphs that may contain cycles, we provide the covariance matching approach:

**exp4**: Covariance matching for general directed graphs
- `exp4_SEM_DG_covmatch_1000.py` - Finite sample experiments (n=1000)
- `exp4_SEM_DG_covmatch_inf.py` - Infinite sample experiments

These experiments demonstrate our method's capability to learn graph structures beyond DAGs, including graphs with directed cycles.

---







## Acknowledgments

We gratefully acknowledge the following works and tools that were used as references and baselines in our implementation:

### Graph Learning Methods

**Spectral Template**:
```bibtex
@article{segarra2017network,
  title={Network topology inference from spectral templates},
  author={Segarra, Santiago and Marques, Antonio G and Mateos, Gonzalo and Ribeiro, Alejandro},
  journal={IEEE Transactions on Signal and Information Processing over Networks},
  volume={3},
  number={3},
  pages={467--483},
  year={2017},
  publisher={IEEE}
}
```

**NOTEARS**:
```bibtex
@inproceedings{zheng2018dags,
  title={DAGs with NO TEARS: Continuous Optimization for Structure Learning},
  author={Zheng, Xun and Aragam, Bryon and Ravikumar, Pradeep and Xing, Eric P.},
  booktitle={Advances in Neural Information Processing Systems},
  volume={31},
  year={2018}
}
```

**DAGMA**:
```bibtex
@inproceedings{bello2022dagma,
  title={DAGMA: Learning DAGs via M-matrices and a Log-Determinant Acyclicity Characterization},
  author={Bello, Kevin and Aragam, Bryon and Ravikumar, Pradeep},
  booktitle={Advances in Neural Information Processing Systems},
  volume={35},
  pages={8226--8239},
  year={2022}
}
```

### Optimization Solvers

**MOSEK**:
```bibtex
@manual{mosek,
  title={The MOSEK Optimization Toolbox for Python Manual. Version 10.2},
  author={{MOSEK ApS}},
  year={2024},
  url={https://docs.mosek.com/latest/pythonapi/index.html}
}
```

**SCIP**:
```bibtex
@article{bestuzheva2021scip,
  title={The SCIP Optimization Suite 8.0},
  author={Bestuzheva, Ksenia and Besan{\c{c}}on, Mathieu and Chen, Wei-Kun and Chmiela, Antonia and Donkiewicz, Tim and van Doornmalen, Jasper and Eifler, Leon and Gaul, Oliver and Gamrath, Gerald and Gleixner, Ambros and others},
  journal={arXiv preprint arXiv:2112.08872},
  year={2021}
}
