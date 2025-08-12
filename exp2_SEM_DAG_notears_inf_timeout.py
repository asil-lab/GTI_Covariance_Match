"""
NOTEARS Grid Search - DAG Inf (with timeout)
"""

import os
import pickle
import numpy as np
import scipy.linalg as slin
import scipy.optimize as sopt
from scipy.special import expit as sigmoid
from pathlib import Path
from tqdm.auto import tqdm
import sys
import time
import signal
sys.path.append('notears-master')
from notears import utils
from notears.linear import notears_linear

class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException()

def notears_linear_with_timeout(X, lambda1, loss_type, timeout_seconds=120, max_iter=100, h_tol=1e-8, rho_max=1e+16, w_threshold=0.3):
    """Solve min_W L(W; X) + lambda1 ‖W‖_1 s.t. h(W) = 0 using augmented Lagrangian with timeout."""
    def _loss(W):
        """Evaluate value and gradient of loss."""
        M = X @ W
        if loss_type == 'l2':
            R = X - M
            loss = 0.5 / X.shape[0] * (R ** 2).sum()
            G_loss = - 1.0 / X.shape[0] * X.T @ R
        elif loss_type == 'logistic':
            loss = 1.0 / X.shape[0] * (np.logaddexp(0, M) - X * M).sum()
            G_loss = 1.0 / X.shape[0] * X.T @ (sigmoid(M) - X)
        elif loss_type == 'poisson':
            S = np.exp(M)
            loss = 1.0 / X.shape[0] * (S - X * M).sum()
            G_loss = 1.0 / X.shape[0] * X.T @ (S - X)
        else:
            raise ValueError('unknown loss type')
        return loss, G_loss

    def _h(W):
        """Evaluate value and gradient of acyclicity constraint."""
        E = slin.expm(W * W)
        h = np.trace(E) - d
        G_h = E.T * W * 2
        return h, G_h

    def _adj(w):
        """Convert doubled variables ([2 d^2] array) back to original variables ([d, d] matrix)."""
        return (w[:d * d] - w[d * d:]).reshape([d, d])

    def _func(w):
        """Evaluate value and gradient of augmented Lagrangian for doubled variables ([2 d^2] array)."""
        W = _adj(w)
        loss, G_loss = _loss(W)
        h, G_h = _h(W)
        obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
        G_smooth = G_loss + (rho * h + alpha) * G_h
        g_obj = np.concatenate((G_smooth + lambda1, - G_smooth + lambda1), axis=None)
        return obj, g_obj

    n, d = X.shape
    w_est, rho, alpha, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
    bnds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    if loss_type == 'l2':
        X = X - np.mean(X, axis=0, keepdims=True)
    
    start_time = time.time()
    
    for _ in range(max_iter):
        if time.time() - start_time > timeout_seconds:
            print(f" [TIMEOUT at {timeout_seconds}s]", end="")
            break
            
        w_new, h_new = None, None
        while rho < rho_max:
            if time.time() - start_time > timeout_seconds:
                print(f" [TIMEOUT at {timeout_seconds}s]", end="")
                break
                
            sol = sopt.minimize(_func, w_est, method='L-BFGS-B', jac=True, bounds=bnds)
            w_new = sol.x
            h_new, _ = _h(_adj(w_new))
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        
        if w_new is None:  # Timeout occurred before getting any w_new
            break
            
        w_est, h = w_new, h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break
    
    W_est = _adj(w_est)
    W_est[np.abs(W_est) < w_threshold] = 0
    
    return W_est

def notears_linear(X, lambda1, loss_type, max_iter=100, h_tol=1e-8, rho_max=1e+16, w_threshold=0.3):
    """Original notears_linear without timeout for test phase."""
    def _loss(W):
        """Evaluate value and gradient of loss."""
        M = X @ W
        if loss_type == 'l2':
            R = X - M
            loss = 0.5 / X.shape[0] * (R ** 2).sum()
            G_loss = - 1.0 / X.shape[0] * X.T @ R
        elif loss_type == 'logistic':
            loss = 1.0 / X.shape[0] * (np.logaddexp(0, M) - X * M).sum()
            G_loss = 1.0 / X.shape[0] * X.T @ (sigmoid(M) - X)
        elif loss_type == 'poisson':
            S = np.exp(M)
            loss = 1.0 / X.shape[0] * (S - X * M).sum()
            G_loss = 1.0 / X.shape[0] * X.T @ (S - X)
        else:
            raise ValueError('unknown loss type')
        return loss, G_loss

    def _h(W):
        """Evaluate value and gradient of acyclicity constraint."""
        E = slin.expm(W * W)
        h = np.trace(E) - d
        G_h = E.T * W * 2
        return h, G_h

    def _adj(w):
        """Convert doubled variables ([2 d^2] array) back to original variables ([d, d] matrix)."""
        return (w[:d * d] - w[d * d:]).reshape([d, d])

    def _func(w):
        """Evaluate value and gradient of augmented Lagrangian for doubled variables ([2 d^2] array)."""
        W = _adj(w)
        loss, G_loss = _loss(W)
        h, G_h = _h(W)
        obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
        G_smooth = G_loss + (rho * h + alpha) * G_h
        g_obj = np.concatenate((G_smooth + lambda1, - G_smooth + lambda1), axis=None)
        return obj, g_obj

    n, d = X.shape
    w_est, rho, alpha, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
    bnds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    if loss_type == 'l2':
        X = X - np.mean(X, axis=0, keepdims=True)
    for _ in range(max_iter):
        w_new, h_new = None, None
        while rho < rho_max:
            sol = sopt.minimize(_func, w_est, method='L-BFGS-B', jac=True, bounds=bnds)
            w_new = sol.x
            h_new, _ = _h(_adj(w_new))
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        w_est, h = w_new, h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break
    W_est = _adj(w_est)
    W_est[np.abs(W_est) < w_threshold] = 0
    
    return W_est


def nse(S_true, S_est):
    """Normalised Squared Error on the weighted adjacency (Frobenius)."""
    num = np.linalg.norm(S_est - S_true, ord="fro")**2
    den = np.linalg.norm(S_true, ord="fro")**2 
    return num / den


# ------------- Configuration ----------
experiment_name = 'dag_inf'
METHOD = 'notears_linear' 
DATA_DIR = Path(f"data/{experiment_name}")
OUT_DIR = Path(f"results/{experiment_name}/{METHOD}")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LAMBDA1_VALUES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
LOSS_TYPE = "l2"
n_sample = np.inf

Ns = [20, 40, 60, 80, 100]

# LAMBDA1_VALUES = [0.01, 0.02]
# Ns = [60]
Ms = [2 * n for n in Ns]
train_exp_list = list(range(10))
test_exp_list = list(range(10))

# ------------- Grid Search on Training Data ----------
print("="*60)
print("PHASE 1: Grid Search on Training Data (DAG Inf) with 2min timeout")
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
            
            # Run NOTEARS with timeout (2 minutes)
            W_est = notears_linear_with_timeout(X_train, lambda1=lambda1, loss_type=LOSS_TYPE, timeout_seconds=120)
            S_est = W_est.T
            err = nse(S_true, S_est)
            all_errors.append(err)
            n_errors.append(err)
            
            print(f"NSE = {err:.4f}")
        
        if n_errors:
            print(f"    N={N} Mean NSE: {np.mean(n_errors):.4f}")
    
    mean_err = np.mean(all_errors)
    std_err = np.std(all_errors)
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
print(f"Using infinite samples (synthesize for NOTEARS)")
print("Note: Test phase runs WITHOUT timeout")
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
        
        # Run NOTEARS with best lambda1 (no timeout for test)
        W_est = notears_linear(X_test, lambda1=best_lambda1, loss_type=LOSS_TYPE)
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