"""
DAGMA Grid Search - DAG Inf with Individual N Tuning and Multiprocessing
"""

import os
import json
import pickle
import numpy as np
from pathlib import Path
from tqdm.auto import tqdm
from multiprocessing import Pool, cpu_count
import sys
sys.path.append('DAGMA')
from dagma.linear import DagmaLinear


def nse(S_true, S_est):
    """Normalised Squared Error on the weighted adjacency (Frobenius)."""
    num = np.linalg.norm(S_est - S_true, ord="fro")**2
    den = np.linalg.norm(S_true, ord="fro")**2 
    return num / den


def evaluate_single_graph(args):
    """Evaluate a single graph with given lambda1 (for multiprocessing)."""
    fname, lambda1, loss_type = args
    
    try:
        with open(fname, "rb") as f:
            data = pickle.load(f)
        
        S_true = data["S"]
        X_train = data["X"]  # Infinite sample data
        
        # Initialize DAGMA model
        dagma = DagmaLinear(loss_type=loss_type, verbose=False)
        
        # Run DAGMA
        W_est = dagma.fit(X_train, lambda1=lambda1)
        S_est = W_est.T
        err = nse(S_true, S_est)
        
        return err
    except Exception as e:
        print(f"Error processing {fname}: {e}")
        return np.inf


def grid_search_for_N(N, M, data_dir, lambda1_values, loss_type, train_exp_list, n_jobs=4):
    """Perform grid search for a specific N value using multiprocessing."""
    print(f"\n{'='*50}")
    print(f"Grid Search for N={N}, M={M} (Infinite samples)")
    print(f"{'='*50}")
    
    best_lambda1 = None
    best_score = float('inf')
    results = {}
    
    for lambda1 in lambda1_values:
        print(f"\nTesting Lambda1 = {lambda1}")
        
        # Prepare arguments for multiprocessing
        args_list = []
        for exp in train_exp_list:
            fname = data_dir / f"N{N}_M{M}_exp{exp}_train.pkl"
            if fname.exists():
                args_list.append((fname, lambda1, loss_type))
        
        # Run evaluations in parallel
        with Pool(n_jobs) as pool:
            errors = pool.map(evaluate_single_graph, args_list)
        
        # Filter out inf values
        valid_errors = [e for e in errors if not np.isinf(e)]
        
        if valid_errors:
            mean_err = np.mean(valid_errors)
            std_err = np.std(valid_errors)
            results[lambda1] = {'mean': mean_err, 'std': std_err, 'errors': valid_errors}
            
            print(f"  Mean NSE = {mean_err:.4f} ± {std_err:.4f} ({len(valid_errors)}/{len(args_list)} successful)")
            
            if mean_err < best_score:
                best_score = mean_err
                best_lambda1 = lambda1
                print(f"  *** New best for N={N}! ***")
    
    return best_lambda1, best_score, results


def test_with_config(config_file, data_dir, out_dir):
    """Test using the saved configuration."""
    print("\n" + "="*60)
    print("PHASE 2: Testing with Optimized Parameters (Infinite samples)")
    print("="*60)
    
    # Load configuration
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    print("Loaded configuration:")
    for N, params in config['best_params_by_N'].items():
        print(f"  N={N}: lambda1={params['lambda1']} (train NSE={params['score']:.4f})")
    
    print("\nNote: Test graphs have DIFFERENT DAG structures from training!")
    print("Note: Using infinite samples")
    print("-"*60)
    
    test_errors_by_n = {}
    test_exp_list = list(range(10))
    
    for N_str, params in config['best_params_by_N'].items():
        N = int(N_str)
        M = 2 * N
        best_lambda1 = params['lambda1']
        
        print(f"\nTesting N={N} with lambda1={best_lambda1}:")
        n_errors = []
        
        for exp in test_exp_list:
            fname = data_dir / f"N{N}_M{M}_exp{exp}_test.pkl"
            
            if not fname.exists():
                continue
                
            with open(fname, "rb") as f:
                data = pickle.load(f)
            
            S_true = data["S"]
            X_test = data["X"]  # Infinite sample data
            
            try:
                # Initialize DAGMA model
                dagma = DagmaLinear(loss_type=config['loss_type'], verbose=False)
                
                # Run DAGMA with best lambda1
                W_est = dagma.fit(X_test, lambda1=best_lambda1)
                S_est = W_est.T
                err = nse(S_true, S_est)
                n_errors.append(err)
                
                print(f"  Test Graph {exp}: NSE = {err:.4f}")
                
                # Save result
                r = {
                    "N": N,
                    "M": M,
                    "graph_idx": exp,
                    "best_err": err,
                    "lambda1": best_lambda1,
                    "S": S_true,
                    "S_est": S_est,
                }
                
                save_name = out_dir / f"N{N}_M{M}_exp{exp}.pkl"
                with open(save_name, "wb") as f_out:
                    pickle.dump(r, f_out, protocol=pickle.HIGHEST_PROTOCOL)
                    
            except Exception as e:
                print(f"  Test Graph {exp}: FAILED - {str(e)}")
        
        test_errors_by_n[N] = n_errors
    
    # Print summary statistics
    print("\n" + "="*60)
    print("Test Results Summary (Infinite samples):")
    print("="*60)
    for N in sorted(test_errors_by_n.keys()):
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


def main():
    # ------------- Configuration ----------
    experiment_name = 'dag_inf'
    METHOD = 'DAGMA' 
    DATA_DIR = Path(f"data/{experiment_name}")
    OUT_DIR = Path(f"results/{experiment_name}/{METHOD}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    CONFIG_FILE = OUT_DIR / "optimal_params.json"
    
    LAMBDA1_VALUES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    LOSS_TYPE = "l2"
    
    Ns = [20, 40, 60, 80, 100]
    Ms = [2 * n for n in Ns]
    train_exp_list = list(range(10))
    
    # Determine number of parallel jobs
    n_jobs = min(cpu_count() - 1, 10)  # Leave one CPU free, max 10 jobs
    
    # ------------- Phase 1: Grid Search ----------
    if not CONFIG_FILE.exists():
        print("="*60)
        print("PHASE 1: Individual Grid Search for Each N (DAGMA Inf)")
        print("="*60)
        print(f"Lambda1 values to test: {LAMBDA1_VALUES}")
        print(f"Graph sizes (N): {Ns}")
        print(f"Training graphs per size: {len(train_exp_list)}")
        print(f"Sample type: Infinite")
        print(f"Parallel jobs: {n_jobs}")
        print("-"*60)
        
        best_params_by_N = {}
        all_results = {}
        
        for N, M in zip(Ns, Ms):
            best_lambda1, best_score, results = grid_search_for_N(
                N, M, DATA_DIR, LAMBDA1_VALUES, LOSS_TYPE, train_exp_list, n_jobs
            )
            
            best_params_by_N[N] = {
                'lambda1': best_lambda1,
                'score': best_score
            }
            all_results[N] = results
            
            print(f"\nBest for N={N}: lambda1={best_lambda1} (NSE={best_score:.4f})")
        
        # Save configuration
        config = {
            'experiment': experiment_name,
            'method': METHOD,
            'loss_type': LOSS_TYPE,
            'sample_type': 'infinite',
            'lambda1_values_tested': LAMBDA1_VALUES,
            'best_params_by_N': best_params_by_N,
            'detailed_results': {str(k): {str(l): v for l, v in val.items() if l != 'errors'} 
                                for k, val in all_results.items()}
        }
        
        with open(CONFIG_FILE, 'w') as f:
            json.dump(config, f, indent=2)
        
        print("\n" + "="*60)
        print("Grid Search Complete! Configuration saved to:", CONFIG_FILE)
        print("="*60)
        print("\nOptimal parameters by N:")
        for N, params in best_params_by_N.items():
            print(f"  N={N}: lambda1={params['lambda1']} (NSE={params['score']:.4f})")
    else:
        print(f"Configuration file already exists: {CONFIG_FILE}")
        print("Skipping grid search phase.")
    
    # ------------- Phase 2: Test ----------
    test_with_config(CONFIG_FILE, DATA_DIR, OUT_DIR)


if __name__ == "__main__":
    main()