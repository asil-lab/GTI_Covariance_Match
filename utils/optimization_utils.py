import numpy as np
import scipy as sp
from scipy.linalg import expm, logm
from numpy.linalg import det
from joblib import Parallel, delayed
import time
import multiprocessing

cpu_threads = multiprocessing.cpu_count()
cpu_threads = np.maximum(cpu_threads, 64) 
# Global constant for Huber loss threshold
DELTA = 2e-2


def unitarize(U):
    """Project matrix U onto the closest unitary matrix using SVD."""
    _U_U, _S_U, _VH_U = sp.linalg.svd(U, lapack_driver='gesvd')
    U_reform = _U_U @ _VH_U
    return U_reform


def huber_grad(x, delta=1e-3):
    """
    Compute gradient of Huber-like function:
        d/dx [Huber_delta(x)]
      = x/delta,     if |x| <= delta
        sign(x),     if |x| >  delta
    """
    abs_x = np.abs(x)
    sign_x = np.sign(x)
    grad = np.where(abs_x <= delta, x / delta, sign_x)
    return grad


def huber_loss(x, delta=DELTA):
    """
    Element-wise Huber-like loss (the antiderivative of huber_grad).

        H_delta(x) =
            0.5 * x^2 / delta      if |x| ≤ delta
            |x| - 0.5 * delta      otherwise

    Using the same delta guarantees ∇H = huber_grad.
    """
    abs_x = np.abs(x)
    quadratic = 0.5 * (x ** 2) / delta
    linear    = abs_x - 0.5 * delta
    return np.where(abs_x <= delta, quadratic, linear)


def partial_diff_U(U, beta, P1, P2, using_huber=True, delta=DELTA):
    """Compute gradient of cost function with respect to U."""
    N = U.shape[0]
    I = np.eye(N)
    
    grad1 = -2 * P1.T @ np.diag(1 - np.diag(P1 @ U @ P2)) @ P2.T
    
    if using_huber:
        grad2 = - P1.T @ huber_grad(I - P1 @ U @ P2, delta=delta) @ P2.T
    else:
        grad2 = - P1.T @ np.sign(I - P1 @ U @ P2) @ P2.T
    
    pd = grad1 + beta * grad2
    return pd


def cost_function(U, P1, P2, beta):
    """
    Compute cost function:
        J(U) = || diag(I - P1 * U * P2) ||_F^2 + beta * || I - P1 * U * P2 ||_1
    """
    I = np.eye(U.shape[0])
    term1 = np.sum(np.diag(I - P1 @ U @ P2) ** 2)
    term2 = beta * np.sum(np.abs(I - P1 @ U @ P2))
    J = term1 + term2
    return J


def cost_fun1(U, P1, P2, beta):
    """Compute only the diagonal term of the cost function."""
    M = P1 @ U @ P2
    I = np.eye(M.shape[0])
    E = I - M
    diag_E = np.diag(E)
    term1 = np.sum(np.abs(diag_E) ** 2)
    return term1


def cost_fun2(U, P1, P2, beta):
    """Compute only the L1 term of the cost function."""
    M = P1 @ U @ P2
    I = np.eye(M.shape[0])
    E = I - M
    term2 = beta * np.sum(np.abs(E))
    return term2



def top_distinct_unitary(W_ks_final, costs):
    inds = np.argsort(costs)
    # inds = inds[:50]

    def dist_unitary(U, U_list):
        if len(U_list) == 0:
            return 999
        dists = []
        for U_i in U_list:
            dists.append(np.linalg.norm(U_i-U, 'fro')**2)
        return np.min(dists)

    candidates = []
    candidates_idx = []
    for i in inds:
        if dist_unitary(W_ks_final[i], candidates) > 0.1:
        # if True:
            candidates.append(W_ks_final[i])
            candidates_idx.append(i)
        if len(candidates) >= 100:
            break
    
    return candidates_idx
def top_distinct_unitary(W_ks_final, costs):
    inds = np.argsort(costs)
    # inds = inds[:50]

    def dist_unitary(U, U_list):
        if len(U_list) == 0:
            return 999
        dists = []
        for U_i in U_list:
            dists.append(np.linalg.norm(U_i-U, 'fro')**2)
        return np.min(dists)

    candidates = []
    candidates_idx = []
    for i in inds:
        # if dist_unitary(W_ks_final[i], candidates) > 1:
        if dist_unitary(W_ks_final[i], candidates) > 0.5:
        # if True:
            candidates.append(W_ks_final[i])
            candidates_idx.append(i)
        # if len(candidates) >= 100:
        if len(candidates) >= cpu_threads:
            break
    
    return candidates_idx

def top_distinct_unitary(W_ks_final, costs, phase = 'search'):
    inds = np.argsort(costs)
    # inds = inds[:50]

    def dist_unitary(U, U_list):
        if len(U_list) == 0:
            return 999
        dists = []
        for U_i in U_list:
            dists.append(np.linalg.norm(U_i-U, 'fro')**2)
        return np.min(dists)

    candidates = []
    candidates_idx = []
    if phase == 'search':
        th = 0.5
    if phase == 'final':
        th = 0.01
    for i in inds:
        # if dist_unitary(W_ks_final[i], candidates) > 1:

        if dist_unitary(W_ks_final[i], candidates) > th:
        # if True:
            candidates.append(W_ks_final[i])
            candidates_idx.append(i)
        # if len(candidates) >= 100:
        if len(candidates) >= cpu_threads:
            break
    
    return candidates_idx

def gen_unitary(N):
    """Generate a random unitary matrix close to identity."""
    th = np.random.uniform(0.4, 0.8)
    _random = sp.stats.ortho_group.rvs(N)
    
    if det(_random) < 0:
        _random[:, 0] = -_random[:, 0]
        _random_real = logm(_random)
        W_k_rot = np.real(expm(th * _random_real))
        W_k_rot[:, 0] = -W_k_rot[:, 0]
    else:
        _random_real = logm(_random)
        W_k_rot = np.real(expm(th * _random_real))
    
    return W_k_rot


def single_run(i_try, N, alpha, max_iter, P1, P2, S, I, V_true,
               step_log=1000, W_k=None, skip_Wk=False,
               using_huber=True, normalize_grad=True,
               if_convergence_check = False
               ):
    """Single optimization run with early stopping and improved convergence."""
    # Import calculate_nse from utils
    from utils.plot_error import calculate_nse
    
    if not skip_Wk:
        if W_k is None:
            W_k = sp.stats.ortho_group.rvs(N)
        else:
            W_k_rot = gen_unitary(N)
            W_k = W_k @ W_k_rot
    
    # Optimization parameters
    mu = 2e-2
    last_scale = 1/5
    decay = last_scale ** (1 / max_iter)
    
    # Early stopping parameters
    cost_list = []
    error_list = []
    patience = 25
    delta = 1e-5
    stop_decrease_times = 0
    
    if skip_Wk:
        patience = 50
        mu = 1e-3
        last_scale = 1/5
        delta = 1e-7
    
    for k in range(max_iter):
        mu *= decay
        Gamma_k = partial_diff_U(W_k, alpha, P1, P2, using_huber=using_huber)
        G_k = Gamma_k @ W_k.T - W_k @ Gamma_k.T
        
        if normalize_grad:
            G_k = G_k / np.linalg.norm(G_k)
        
        R_tilde_k = expm(-mu * G_k)
        W_k = R_tilde_k @ W_k

        # Record cost & error and check for early stopping
        if (k+1) % step_log == 0 or (k == max_iter - 1):
            current_cost = cost_function(W_k, P1, P2, alpha)
            current_err = calculate_nse(S, I - P1 @ W_k @ P2)
            if if_convergence_check:
                if k >= patience:
                    min_cost = np.min(cost_list)
                    if current_cost > min_cost - delta:
                        stop_decrease_times += 1
                    else:
                        stop_decrease_times = 0
                    if stop_decrease_times >= patience:
                        break

            cost_list.append(current_cost)
            error_list.append(current_err)
    
    final_cost = cost_function(W_k, P1, P2, alpha)
    final_err = calculate_nse(S, I - P1 @ W_k @ P2)
    return W_k, final_cost, final_err, cost_list, error_list


def gen_dg(N, M, mode='DG_real'):
    """Generate directed graph."""
    from utils.gen_graph import gen_random_graph
    import networkx as nx
    
    G = gen_random_graph(N, M, mode=mode)
    S_0 = nx.adjacency_matrix(G).todense()
    _G = nx.DiGraph(S_0)
    S = S_0.copy()
    return S, _G


def generate_data(N, M, T, infiniteT, import_from_file=False, folder_path=None, exp_number=0):
    """Generate or load experimental data."""
    import pickle
    
    if not import_from_file:
        S, _G = gen_dg(N, M, mode='DG_real')
        S = np.array(S, dtype=float)
        I = np.eye(N)

        H = np.linalg.inv(I - S)
        Sigma_x = I
        Sigma_y = H @ Sigma_x @ H.T
        T_samples = T
        
        Y = np.random.multivariate_normal(np.zeros(N), Sigma_y, T_samples).T
        C_y = (Y @ Y.T) / T_samples
        
        L_y = np.linalg.cholesky(C_y)
        if infiniteT:
            L_y = np.linalg.cholesky(Sigma_y)

        L_x = np.linalg.cholesky(Sigma_x)
    
    if import_from_file:
        data_path = folder_path / f"N{N}_M{M}_exp{exp_number}.pkl"
        with data_path.open("rb") as f:
            data = pickle.load(f)
        S = data['S']
        I = np.eye(N)
        H = np.linalg.inv(I - S)
        Sigma_x = data['Sigma_x']
        C_y = data['C_y']
        Sigma_y = data['Sigma_y']
        L_x = np.linalg.cholesky(Sigma_x)
        L_y = np.linalg.cholesky(C_y)
        
    P1 = L_x
    P2 = np.linalg.inv(L_y)
    V_true = np.linalg.inv(P1) @ np.linalg.inv(H) @ np.linalg.inv(P2)

    return S, C_y, L_y, L_x, P1, P2, V_true