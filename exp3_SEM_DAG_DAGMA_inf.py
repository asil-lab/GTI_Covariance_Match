"""
DAGMA Grid Search - DAG Inf
"""

import os
import pickle
import numpy as np
from pathlib import Path
from tqdm.auto import tqdm
import sys
sys.path.append('DAGMA')
from dagma.linear import DagmaLinear


def nse(S_true, S_est):
    """Normalised Squared Error on the weighted adjacency (Frobenius)."""
    num = np.linalg.norm(S_est - S_true, ord="fro")**2
    den = np.linalg.norm(S_true, ord="fro")**2 
    return num / den


# ------------- Configuration ----------
experiment_name = 'dag_inf'
METHOD = 'DAGMA' 
DATA_DIR = Path(f"data/{experiment_name}")
OUT_DIR = Path(f"results/{experiment_name}/{METHOD}")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LAMBDA1_VALUES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
# LAMBDA1_VALUES = [0.01, 0.02]
LOSS_TYPE = "l2"
n_sample = np.inf

Ns = [20, 40, 60, 80, 100]
# Ns = [100]
Ms = [2 * n for n in Ns]
train_exp_list = list(range(10))
test_exp_list = list(range(10))

# ------------- Grid Search on Training Data ----------
print("="*60)
print("PHASE 1: Grid Search on Training Data (DAGMA Inf)")
print("="*60)
print(f"Lambda1 values to test: {LAMBDA1_VALUES}")
print(f"Graph sizes (N): {Ns}")
print(f"Training graphs per size: {len(train_exp_list)}")
print(f"Sample type: {n_sample} (infinite)")
print("-"*60)

best_lambda1 = None
best_score = float('inf')

for idx, lambda1 in enumerate(LAMBDA1_VALUES):
    print(f"\n[{idx+1}/{len(LAMBDA1_VALUES)}] Testing Lambda1 = {lambda1}")
    all_errors = []
    
    for N, M in zip(Ns, Ms):
        print(f"  Processing N={N}, M={M}...")
        n_errors = []
        
        for exp in train_exp_list:
            fname = DATA_DIR / f"N{N}_M{M}_exp{exp}_train.pkl"
            
            if not fname.exists():
                continue
                
            with open(fname, "rb") as f:
                data = pickle.load(f)
            
            S_true = data["S"]
            W_true = data["W_true"]
            
            # Read X directly from data file
            X_train = data["X"]
            
            print(f"    Train Graph {exp}: X.shape = {X_train.shape} (inf sample)", end=" ")
            
            try:
                # Initialize DAGMA model
                dagma = DagmaLinear(loss_type=LOSS_TYPE, verbose=False)
                
                # Run DAGMA
                W_est = dagma.fit(X_train, lambda1=lambda1)
                S_est = W_est.T
                err = nse(S_true, S_est)
                all_errors.append(err)
                n_errors.append(err)
                
                print(f"NSE = {err:.4f}")
                
            except Exception as e:
                print(f"FAILED - {str(e)}")
                n_errors.append(np.inf)
                all_errors.append(np.inf)
        
        if n_errors:
            valid_errors = [e for e in n_errors if not np.isinf(e)]
            if valid_errors:
                print(f"    N={N} Mean NSE: {np.mean(valid_errors):.4f}")
    
    valid_errors = [e for e in all_errors if not np.isinf(e)]
    if valid_errors:
        mean_err = np.mean(valid_errors)
        std_err = np.std(valid_errors)
        print(f"\n  Lambda1={lambda1}: Overall Mean NSE = {mean_err:.4f} ± {std_err:.4f}")
        
        if mean_err < best_score:
            best_score = mean_err
            best_lambda1 = lambda1
            print(f"  *** New best lambda1 found! ***")

print("\n" + "="*60)
print(f"Grid Search Complete!")
print(f"Best Lambda1: {best_lambda1} (Mean NSE: {best_score:.4f})")
print("="*60)

# ------------- Test with Best Lambda1 ----------
print("\n" + "="*60)
print(f"PHASE 2: Testing with Best Lambda1 = {best_lambda1}")
print("="*60)
print("Note: Test graphs have DIFFERENT DAG structures from training!")
print(f"Using infinite samples (synthesize for DAGMA)")
print("-"*60)

test_errors_by_n = {N: [] for N in Ns}

for exp in test_exp_list:
    print(f"\nTest Graph {exp}:")
    
    for N, M in zip(Ns, Ms):
        fname = DATA_DIR / f"N{N}_M{M}_exp{exp}_test.pkl"
        
        if not fname.exists():
            continue
            
        with open(fname, "rb") as f:
            data = pickle.load(f)
        
        S_true = data["S"]
        W_true = data["W_true"]
        graph_i = exp
        
        # Read X directly from data file
        X_test = data["X"]
        
        print(f"  Processing N={N}, M={M}: X.shape = {X_test.shape} (inf sample)", end=" ")
        
        try:
            # Initialize DAGMA model
            dagma = DagmaLinear(loss_type=LOSS_TYPE, verbose=False)
            
            # Run DAGMA with best lambda1
            W_est = dagma.fit(X_test, lambda1=best_lambda1)
            S_est = W_est.T
            err = nse(S_true, S_est)
            test_errors_by_n[N].append(err)
            
            print(f"NSE = {err:.4f}")
            
            # Save result
            r = {
                "N": N,
                "M": M,
                "graph_idx": graph_i,
                "best_err": err,
                "S": S_true,
                "S_est": S_est,
            }
            
            save_name = OUT_DIR / f"N{N}_M{M}_exp{graph_i}.pkl"
            with open(save_name, "wb") as f_out:
                pickle.dump(r, f_out, protocol=pickle.HIGHEST_PROTOCOL)
                
        except Exception as e:
            print(f"FAILED - {str(e)}")

# Print summary statistics
print("\n" + "="*60)
print("Test Results Summary (Infinite):")
print("="*60)
for N in Ns:
    if test_errors_by_n[N]:
        mean_err = np.mean(test_errors_by_n[N])
        std_err = np.std(test_errors_by_n[N])
        print(f"N={N:3d}: Mean NSE = {mean_err:.4f} ± {std_err:.4f} (n={len(test_errors_by_n[N])})")

all_test_errors = []
for errors in test_errors_by_n.values():
    all_test_errors.extend(errors)

if all_test_errors:
    print("-"*60)
    print(f"Overall Test Performance: {np.mean(all_test_errors):.4f} ± {np.std(all_test_errors):.4f}")
print("="*60)