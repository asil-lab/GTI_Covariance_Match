"""
Main experiment script for graph size inference optimization.
Extracted from experiment_graph_size_inf.ipynb
"""

import os
import pickle
import time
import numpy as np
import scipy as sp
from joblib import Parallel, delayed

# Import utility functions
from utils.gen_graph import gen_random_graph
from utils.plot_error import calculate_nse
from utils.optimization_utils import (
    gen_unitary, top_distinct_unitary, single_run, cost_function
)
import networkx as nx
from pathlib import Path
import multiprocessing

cpu_threads = multiprocessing.cpu_count()
cpu_threads = np.maximum(cpu_threads, 64) 
print(f"Number of CPU threads: {cpu_threads}")


def gen_dg(N, M, mode='DG_real'):
    """Generate directed graph."""
    G = gen_random_graph(N, M, mode=mode)
    S_0 = nx.adjacency_matrix(G).todense()
    _G = nx.DiGraph(S_0)
    S = S_0.copy()
    return S, _G


def run_experiment():
    """Main experiment function."""
    # Experiment parameters
    Ns = [20, 30, 40, 50, 60, 70, 80, 90, 100]
    Ms = [2 * n for n in Ns]
    num_graph_per_example = 10
    T = int(1e3)
    infiniteT = True
    
    # Optimization hyperparameters
    alpha = 1e-2
    num_outer_loops_list = [40, 40, 40, 40, 50, 80, 80, 80, 80]
    num_outer_loops_list = [200] * 10  # For testing purposes, use fewer outer loops
    max_tries = cpu_threads
    start_tries = cpu_threads*4
    max_iter = int(1e4)
    step_log = 10
    njobs = -1
    
    # Control flags
    if_override = True
    regen_graphs = True
    regen_init_unitary = True
    if_convergence_check = False
    # Create output directory
    experiment_name = "DG_inf"
    # import Path 
    method = 'CovMatch'

    DATA_DIR = Path(f"data/{experiment_name}")
    out_dir = Path(f"results/{experiment_name}/{method}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Select which graph sizes to run
    run_graph_Ns = [20, 40, 60, 80, 100]
    # run_graph_Ns = [100]
    
    for graph_i in range(num_graph_per_example):
        
        for idx, (N, M) in enumerate(zip(Ns, Ms)):

            if N not in run_graph_Ns:
                continue
            
            print(f"\n------------------------")
            print(f"  Now running N={N}, M={M}")
            print(f"------------------------\n")
            # Create subdirectory for this (N,M) pair
            # nm_subdir = os.path.join(out_dir, f"N_{N}_M_{M}")
            # os.makedirs(nm_subdir, exist_ok=True)
            num_outer_loops = num_outer_loops_list[idx]
            using_huber = True
            normalize_grad = True
            if_special_graph = False
            phase = 'search'

            # if if_override is False:
            #     existing_files = os.listdir(out_dir)
            #     i_largest = max(
            #         [int(f.split('_')[1].split('.')[0]) for f in existing_files]
            #     ) if existing_files else -1
            #     graph_i = i_largest + 1

            if regen_graphs:
                # Load data from previously generated DAG_inf files
                # data_file = from pathlib import Pathf"data/dag_inf/N{N}_M{M}_exp{graph_i}_train.pkl"
                # data_file = DATA_DIR / f"N{N}_M{M}_exp{graph_i}_test.pkl"

                # try:
                #     with open(data_file, 'rb') as f:
                #         dag_data = pickle.load(f)
                #     # Extract the adjacency matrix S from the loaded data
                #     S = dag_data['S'].T  # Note: DAG data uses W_true.T as S
                #     S = np.array(S, dtype=float)
                #     print(f"Loaded graph from {data_file}")
                # except FileNotFoundError:
                #     print(f"Warning: Could not find {data_file}, generating new graph")
                #     # Fallback to original generation if file not found
                #     S, _G = gen_dg(N, M, mode='DG_real')
                #     S = np.array(S, dtype=float)
                S, _G = gen_dg(N, M, mode='DG_real')
                S = np.array(S, dtype=float)            
            
            I = np.eye(N)

            # Generate system matrices
            H = np.linalg.inv(I - S)
            Sigma_x = I
            Sigma_y = H @ Sigma_x @ H.T

            # Generate observations
            T_samples = T
            Y = np.random.multivariate_normal(np.zeros(N), Sigma_y, T_samples).T
            C_y = (Y @ Y.T) / T_samples
            
            # Cholesky decomposition
            L_y = np.linalg.cholesky(C_y)
            if infiniteT:
                L_y = np.linalg.cholesky(Sigma_y)

            L_x = np.linalg.cholesky(Sigma_x)

            # Define transformation matrices
            P1 = L_x
            P2 = np.linalg.inv(L_y)

            # Compute true solution
            V_true = np.linalg.inv(P1) @ np.linalg.inv(H) @ np.linalg.inv(P2)
            cost_true = cost_function(V_true, P1, P2, alpha)

            # Initialize candidate pool
            if regen_init_unitary:
                candidate_Wk_list = [sp.stats.ortho_group.rvs(N) for _ in range(start_tries)]
                candidate_cost_list = [cost_function(Wk, P1, P2, alpha) 
                                    for Wk in candidate_Wk_list]
                
                best_cost = np.min(candidate_cost_list)
                best_cost_idx = np.argmin(candidate_cost_list)

                max_counter = 0
                W_k_trace = []
                W_k_trace.append(candidate_Wk_list[best_cost_idx])

            all_outer_loop_data = []

            # Main optimization loop
            for outer_i in range(num_outer_loops):
                print(f"\n=== Outer loop {outer_i} ===")

                def pick_random_candidate(cands):
                    if len(cands) == 0:
                        return None
                    else:
                        idx_rand = np.random.randint(len(cands))
                        return cands[idx_rand]

                skip_Wks = [False] * max_tries
                W_ks_random = [pick_random_candidate(candidate_Wk_list) 
                             for _ in range(max_tries)]
                
                if len(candidate_Wk_list) > 0:
                    for i in range(len(candidate_Wk_list)):
                        skip_Wks.insert(0, True)
                        W_ks_random.insert(0, candidate_Wk_list[i])

                # Parallel optimization runs
                print(f"Running {len(skip_Wks)} trials in parallel")
                time_start = time.time()
                print(f"Using huber: {using_huber}, normalize_grad: {normalize_grad}")
                results = Parallel(n_jobs=njobs)(
                    delayed(single_run)(
                        i_try, N, alpha, max_iter,
                        P1, P2, S, I, V_true,
                        step_log=step_log,
                        W_k=W_ks_random[i_try],
                        skip_Wk=skip_Wks[i_try],
                        using_huber=using_huber,
                        normalize_grad=normalize_grad,
                        if_convergence_check=if_convergence_check
                    )
                    for i_try in range(len(skip_Wks))
                )
                print(f"Parallel execution time: {time.time() - time_start:.2f} seconds")
                
                # Collect results
                W_ks_final = []
                costs = []
                errors = []
                cost_traces_all = []
                err_traces_all = []

                for (W_k_i, c_i, e_i, cost_trace_i, err_trace_i) in results:
                    W_ks_final.append(W_k_i)
                    costs.append(c_i)
                    errors.append(e_i)
                    cost_traces_all.append(cost_trace_i)
                    err_traces_all.append(err_trace_i)

                # Select distinct candidates
                top_idx = top_distinct_unitary(W_ks_final, costs, phase = phase)
                candidate_Wk_list = [W_ks_final[i] for i in top_idx]
                candidate_cost_list = [costs[i] for i in top_idx]
                candidate_err_list = [errors[i] for i in top_idx]
                candidate_cost_trace = [cost_traces_all[i] for i in top_idx]
                candidate_err_trace = [err_traces_all[i] for i in top_idx]

                best_cost_new = candidate_cost_list[0]
                best_err_new = candidate_err_list[0]
                print(f"Minimum cost in this outer loop = {best_cost_new}, error = {best_err_new}")
                print(f"Minimum error in candidates = {np.min(candidate_err_list)}")
                idx_min_err = np.argmin(candidate_err_list)
                print(f"   => err={candidate_err_list[idx_min_err]}, cost={candidate_cost_list[idx_min_err]}, idx={idx_min_err}")
                # number of iterations used
                print(f"Number of iterations used: {len(cost_traces_all[idx_min_err])}")
                print(f"Cost for V_true = {cost_true}")
                print(f"Number of candidates = {len(candidate_Wk_list)}")

                # Check for improvement
                if (best_cost - best_cost_new)> 1e-4:
                    print("Better solution found")
                    best_cost = best_cost_new
                    max_counter = 0
                    W_k_trace.append(candidate_Wk_list[0])
                    best_err = best_err_new
                else:
                    max_counter += 1

                # Adaptive parameter adjustment
                # if candidate_err_list[0] < 1e-2 and max_counter >= 10:
                #     print("Error is small, not using huber.")
                #     using_huber = False
                # if candidate_err_list[0] < 1e-6 and max_counter >= 15:
                #     print("Error is very small, skip the loop.")
                #     using_huber = False
                #     break
                # if max_counter >= 10:
                #     print("For max_counter >= 10, not using huber.")
                #     using_huber = False
                if max_counter >= 30:
                    print("For max_counter >= 30, not using huber.")
                    using_huber = False
                    phase = 'final'
                if outer_i >= num_outer_loops//2:
                    using_huber = False
                    phase = 'final'
                    print("huber is not used after half of the outer loops.")
                
                # Reset if stuck
                if max_counter >= 35 and using_huber == False:
                    # exit and print
                    print("Long time no improvement, exiting.")
                    break
                # Reset if stuck
                # if max_counter >= 30:
                #     # exit and print
                #     print("Long time no improvement, exiting.")
                #     break
                
                # Check for special case
                if best_cost_new < cost_true:
                    print("Current cost is less than true cost")
                    if_special_graph = True
                    # break
                print(f"max counter = {max_counter}")
                # Record loop data
                loop_data = {
                    "best_cost_new": best_cost_new,
                    "best_err_new": best_err_new,
                    "best_err_in_candidates": np.min(candidate_err_list),
                    "num_candidates": len(candidate_Wk_list),
                }
                all_outer_loop_data.append(loop_data)

            # Save results
            save_name = os.path.join(out_dir, f"N{N}_M{M}_exp{graph_i}.pkl")
            if if_special_graph:
                save_name = os.path.join(out_dir, f"N{N}_M{M}_exp{graph_i}_special.pkl")
            data = dict(
                S=S,
                S_est=I - P1 @ candidate_Wk_list[0] @ P2,
                V_true=V_true,
                V_est=candidate_Wk_list[0],
                N=N,
                M=M,
                graph_idx=graph_i,
                adjacency=S,
                cost_true=cost_true,
                last_candidate_Wk_list=candidate_Wk_list,
                last_candidate_cost_list=candidate_cost_list,
                last_candidate_err_list=candidate_err_list,
                W_k_trace=W_k_trace,
                all_outer_loop_data=all_outer_loop_data,
                best_cost=best_cost,
                nse = best_err,
            )

            with open(save_name, 'wb') as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

            print(f"\n(N={N}, M={M}, graph_i={graph_i}) finished, results saved to {save_name}.\n")

    print("All experiments finished.")


if __name__ == "__main__":
    run_experiment()