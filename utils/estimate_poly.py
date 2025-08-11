import numpy as np
from sympy import symbols, diff, solve, im, re
from .gen_signal import *
import cvxpy as cp
import networkx as nx

def find_extrema(coefficients):
    # Generate the polynomial
    x = symbols('x')
    N = len(coefficients) - 1
    poly = sum(c * x**(N-i) for i, c in enumerate(coefficients))
    # print(poly)
    # Compute the first derivative
    first_derivative = diff(poly, x)
    
    # Solve for the roots of the first derivative (critical points)
    critical_points = solve(first_derivative, x)
    # print(critical_points)
    
    # Filter out complex solutions, keep only real solutions
    tol = 1e-10
    real_critical_points = [point.evalf() for point in critical_points if abs(im(point)) < tol]
    
    # Compute the second derivative
    second_derivative = diff(first_derivative, x)
    
    # Determine the type of extrema
    extrema = []
    for point in real_critical_points:
        second_derivative_value = second_derivative.subs(x, re(point)).evalf()
        if second_derivative_value > 0:
            extrema_type = 'minimum'
        elif second_derivative_value < 0:
            extrema_type = 'maximum'
        else:
            extrema_type = 'inflection point'
        # convert to float
        point = float(re(point))
        extrema.append(((point), extrema_type))
    
    return extrema

def min_distance(point, extrema_ys):

    distances = np.abs(np.array(extrema_ys) - point)/np.abs(extrema_ys)
    try:
        return np.min(distances)
    except:
        return 1e10

def min_location(point, extrema_ys, tol = None):
    if tol is not None:
        distances = np.abs(np.array(extrema_ys) - point)/np.abs(extrema_ys)
        # return all locations within the tolerance
        return np.where(distances < tol)[0]
    else:
        distances = np.abs(np.array(extrema_ys) - point)
        return np.argmin(distances)
    
    
def gen_candidates(h_S_est, coefficients):
    N = h_S_est.shape[0]
    eig_values, eig_vectors = np.linalg.eigh(h_S_est)
    U = eig_vectors
    h_Lam = np.diag(eig_values)

    extrema_xs = find_extrema(coefficients)

    extrema_ys = []

    for point, extrema_type in extrema_xs:
        # print(point)
        extrema_ys.append(h(point,coefficients)[0])
        # break
    extrema_ys


    candidates = np.zeros((N, (len(coefficients)-1)*2))
    candidates = []

    # largest len
    max_roots = 0
    for i in range(N):
        Lam_i = h_Lam[i,i]
        c_k = coefficients.copy()
        c_k[-1] -= (Lam_i)

        roots = np.roots(c_k)
        
        # candidates.append(np.real(roots))
        # candidates.append((roots))
        
        # 1.
        # # only get the real roots
        # roots = roots[np.isreal(roots)]
        
        # 2.
        # if the imaginary part is small enough
        roots = roots[np.abs(np.imag(roots))<0.2]
        
        roots = np.sign(np.real(roots)) * np.abs(roots)
        # remove duplicate
        roots = np.unique(roots)
        
        # 3.
        roots = roots[np.isreal(roots)]
        # distance between Lam_i to extrema_ys
        tol = 1
        if min_distance(Lam_i, extrema_ys) < tol:
            min_idxes = min_location(Lam_i, extrema_ys, tol = tol)
            xs_to_append = [extrema_xs[i][0] for i in min_idxes]
            roots = np.concatenate((roots, xs_to_append))
            
            
        
        candidates.append(np.real(roots))

        if len(roots) > max_roots:
            max_roots = len(roots)
            
    candidates_array = np.ones((N, max_roots))*100
    # for i in range(N):
    #     candidate_i = candidates[i]
    #     # repeat to max_roots
    #     candidate_i_append = np.tile(candidate_i, max_roots//len(candidate_i)+1)
    #     candidate_i_append = candidate_i_append[:max_roots]
    #     candidates_array[i] = candidate_i_append
    for i in range(N):
        candidate_i = candidates[i]
        # repeat to max_roots
        candidate_i_append = np.tile(candidate_i, max_roots//len(candidate_i)+1)
        candidate_i_append = candidate_i_append[:max_roots]
        candidates_array[i,0:len(candidate_i)] = candidate_i

    return candidates, U
    
def solve_for_Q(U, candidates, is_Lap = False):
    N = U.shape[0]
    W = U * U
    WW = W.T @ W
    q = cp.Variable((N+1,1))

    _C = np.zeros((N+1,N+1))
    _C[1:,1:] = WW
    
    if is_Lap:
        _C_11 = N
        _C_12 = - np.ones((1,N)) @ W
        _C_21 = - W.T @ np.ones((N,1))
        _C_22 = W.T @ W
        
        _C = np.block([[_C_11,_C_12],
                       [_C_21,_C_22]])

    Q = cp.Variable((N+1,N+1),symmetric=True)
    Q_lower = Q[1:,1:]
    Q_diag = cp.diag(Q)
    _S_est = U @ cp.diag(Q[0,1:]) @ U.T

    objective = cp.Minimize(cp.trace(_C @ Q)
                            # +5e-2*cp.norm(Q,2)
                            # +1e-2*cp.norm(Q_lower,2)
                            + 5e-2*cp.norm(Q_diag,2)
                            +1e-2*cp.norm(_S_est,1)
                            )

    constraints = []
    constraints.append(Q >> 0)
    constraints.append(Q[0,0] == 1)

    for i in range(N):
        candidate_i = candidates[i].copy()
        # range from min to max
        candidate_i = np.sort(candidate_i)
        if len(candidate_i) > 2:
            for j in range(len(candidate_i)-1):
                x_0_i = Q[0,i+1]
                x_i_i = Q[i+1,i+1]
                
                x_1 = candidate_i[j+1]
                y_1 = candidate_i[j+1]**2
                x_2 = candidate_i[j]
                y_2 = candidate_i[j]**2
                
                # k = (candidate_i[j+1]**2-candidate_i[j]**2)/(candidate_i[j+1]-candidate_i[j])
                k = (y_1-y_2)/(x_1-x_2)
                constraints.append((x_i_i - y_2)>=k*(x_0_i-x_2))
            
            x_0_i = Q[0,i+1]
            x_i_i = Q[i+1,i+1]
                
            
            x_1 = candidate_i[0]
            y_1 = candidate_i[0]**2
            x_2 = candidate_i[len(candidate_i)-1]
            y_2 = candidate_i[len(candidate_i)-1]**2
            
            k = (y_1-y_2)/(x_1-x_2)
            constraints.append((x_i_i - y_1)<=k*(x_0_i-x_1))
            
        if len(candidate_i) == 2:
            x_0_i = Q[0,i+1]
            x_i_i = Q[i+1,i+1]

            x_1 = candidate_i[0]
            y_1 = candidate_i[0]**2
            x_2 = candidate_i[1]
            y_2 = candidate_i[1]**2
            
            constraints.append(x_i_i >= np.min((y_1,y_2)))
            constraints.append(x_i_i <= np.max((y_1,y_2)))
            constraints.append(x_0_i >= np.min((x_1,x_2)))
            constraints.append(x_0_i <= np.max((x_1,x_2)))
        
        if len(candidate_i) == 1:
            x_0_i = Q[0,i+1]
            x_i_i = Q[i+1,i+1]
            
            x_1 = candidate_i[0]
            y_1 = candidate_i[0]**2
            
            constraints.append(x_i_i == y_1)
            constraints.append(x_0_i == x_1)
            

    problem = cp.Problem(objective, constraints)

    obj_val = problem.solve(solver=cp.CLARABEL,
                            verbose=False,
                            max_iter=1000,
                            tol_feas=1e-14, 
                            tol_gap_abs=1e-14, 
                            tol_gap_rel=1e-12,
                            # stop_ratio=10
                            )


    # get Q 
    Q.value

    return Q

def gen_S_est_from_Q(Q, U, is_Lap = False):

    eig_Q, eig_vecs_Q = np.linalg.eig(Q.value)

    if eig_vecs_Q[0,0] < 0:
        q_est = (eig_vecs_Q[:,0]*np.sqrt(eig_Q[0]))[1:] * -1
    else:
        q_est = (eig_vecs_Q[:,0]*np.sqrt(eig_Q[0]))[1:]
            
    S_est = U @ np.diag(q_est) @ U.T
    # diag to be 0
    if is_Lap:
        np.fill_diagonal(S_est, 1)
    else:
        np.fill_diagonal(S_est, 0)
    return S_est

def index_to_pair(ind, n_tf):
    ind -= 1  # Adjust for zero-based index in Python
    j = ind // n_tf  # Determine the column
    i = ind % n_tf  # Determine the row
    return i, j



def eval_protein_contact(net, contact):
    contact = (contact > 0).astype(float)
    net = np.triu(net)
    contact = np.triu(contact)
    n = contact.shape[0]
    net_vec = net[np.triu_indices(n)]
    contact_vec = contact[np.triu_indices(n)]

    # Sorting predictions
    I = np.argsort(-net_vec)
    
    # Only consider top 250 predictions
    net_vec_sorted = net_vec[I[:250]]
    contact_vec_sorted = contact_vec[I[:250]]
    l = len(net_vec_sorted)
    sum_enrich = np.zeros(l)

    metric1 = np.zeros(l)
    metric2 = np.zeros(l)
    metric3 = np.zeros(l)

    contact_temp1 = np.zeros_like(contact)
    contact_temp2 = np.zeros_like(contact)
    contact_temp3 = np.zeros_like(contact)

    # Initialize metrics for the first prediction
    if contact_vec_sorted[0] == 1:
        sum_enrich[0] = 1
        x, y = index_to_pair(I[0], n)
        metric1[0] = 1
        metric2[0] = 1
        metric3[0] = 1
        contact_temp1[x, y] = 1
        contact_temp1[y, x] = 1
        contact_temp2[x, y] = 1
        contact_temp2[y, x] = 1
        contact_temp3[x, y] = 1
        contact_temp3[y, x] = 1

    for i in range(1, l):
        sum_enrich[i] = sum_enrich[i - 1] + contact_vec_sorted[i]
        x, y = index_to_pair(I[i], n)

        # Non-redundant (no path)
        G = nx.from_numpy_array(contact_temp1, create_using=nx.Graph)
        try:
            b = nx.shortest_path_length(G, x, y)
        except nx.NetworkXNoPath:
            b = float('inf')
        
        if b == float('inf') and contact_vec_sorted[i] == 1:
            metric1[i] = metric1[i - 1] + 1
        else:
            metric1[i] = metric1[i - 1]
        
        contact_temp1[x, y] = 1
        contact_temp1[y, x] = 1

        # Non-redundant discovery rate, window based (w=1 and w=2)
        for w, metric, contact_temp in [(1, metric2, contact_temp2), (2, metric3, contact_temp3)]:
            x_low = max(x - w, 0)
            x_high = min(x + w + 1, n)
            y_low = max(y - w, 0)
            y_high = min(y + w + 1, n)
            
            if np.sum(contact_temp[x_low:x_high, y_low:y_high]) == 0 and contact_vec_sorted[i] == 1:
                metric[i] = metric[i - 1] + 1
            else:
                metric[i] = metric[i - 1]
            
            contact_temp[x, y] = 1
            contact_temp[y, x] = 1

    total_contact = np.sum(contact)
    sum_enrich /= total_contact
    metric1 /= total_contact
    metric2 /= total_contact
    metric3 /= total_contact

    return sum_enrich, metric1, metric2, metric3


def ND(mat, beta=0.99, alpha=1.0, control=0):
    """
    Network Deconvolution function to distinguish direct dependencies in a network.

    Parameters:
    mat : numpy.ndarray
        The input relevance matrix, assumed to be square. The element mat[i, j] should represent
        the similarity between nodes i and j. The matrix should contain non-negative values.
    beta : float, optional
        The scaling parameter used to map the largest absolute eigenvalue of the direct
        dependency matrix to beta. Should be between 0 and 1.
    alpha : float, optional
        Fraction of edges of the observed dependency matrix to be kept in the deconvolution process.
        Should be in the interval (0, 1].
    control : int, optional
        Control parameter to determine the output:
        - 0: Direct weights for observed interactions only.
        - 1: Direct weights for both observed and non-observed interactions.

    Returns:
    numpy.ndarray
        The output deconvolved matrix, representing the direct edge weights between nodes.
    """

    # Remove self-loops by setting the diagonal to zero
    np.fill_diagonal(mat, 0)

    # Apply thresholding to keep only a fraction of the edges based on the alpha value
    threshold = np.quantile(mat, 1 - alpha)
    mat_th = np.where(mat >= threshold, mat, 0)

    # Ensure the matrix is symmetric
    mat_th = (mat_th + mat_th.T) / 2

    # Perform eigen decomposition on the thresholded and symmetric matrix
    D, U = np.linalg.eig(mat_th)

    # Adjust eigenvalues according to beta
    lam_n = np.abs(np.min(D))
    lam_p = np.abs(np.max(D))
    m1 = lam_p * (1 - beta) / beta
    m2 = lam_n * (1 + beta) / beta
    
    # print(lam_p, lam_n)
    
    # print(m1, m2)
    
    # m = max(m1, m2)
    
    m = lam_n * 2

    # Network deconvolution by adjusting eigenvalues
    for i in range(len(D)):
        D[i] = D[i] / (m + D[i])
    D = np.diag(D)
    mat_new1 = U @ D @ np.linalg.inv(U)
    return mat_new1
    # plt.imshow(mat_new1, cmap='gray')

    # Adjust matrix based on control parameter
    if control == 0:
        ind_edges = (mat_th > 0).astype(float)
        ind_nonedges = (mat_th == 0).astype(float)
        m1 = np.max(mat * ind_nonedges)
        m2 = np.min(mat_new1)
        # print(m1, m2)
        mat_new2 = (mat_new1 + max(m1 - m2, 0)) * ind_edges + (mat * ind_nonedges)
    elif control == 1:
        m2 = np.min(mat_new1)
        mat_new2 = mat_new1 + max(-m2, 0)

    # Linearly scale the output matrix to be between 0 and 1
    m1 = np.min(mat_new2)
    m2 = np.max(mat_new2)
    mat_nd = (mat_new2 - m1) / (m2 - m1)

    return mat_nd