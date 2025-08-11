import numpy as np
from .gen_graph import get_adjacency_matrix



def h(S,_coefficients, reverse = False):
    # high order to low order
    # convert S to a matrix
    if reverse:
        coefficients = _coefficients[::-1]
    else:
        coefficients = _coefficients
    order = len(coefficients)-1
    S = np.array(S)
    if len(S.shape) == 0:
        S = S.reshape(1, 1)
    h_S = np.zeros(S.shape)
    # print(coefficients)
    for i in range(len(coefficients)):
        term_i = np.eye(S.shape[0])*coefficients[-i-1]
        # print('1')
        # print(term_i)
        for j in range(i):
            term_i = term_i @ S
        # print('2')
        # print(term_i)
        h_S += term_i
    return h_S

def gen_signal_from_graph(
                          graph, 
                          model_type = "SEM", 
                          noise_variance = 1, 
                          coefficients = None,
                          Sigma_x = None,
                          mu_x = None,
                          ):
    '''
    graph: the matrix expressing the graph
    model_type: the type of model to use to generate the signal
                can be "SEM", "GGM" or "SBM"
    noise_variance: the variance of the noise in SEM model
    '''
    S_t = get_adjacency_matrix(graph)
    # if S_t is not a square matrix, reshape it to a square matrix
    if S_t.shape[0] != S_t.shape[1]:
        N = int(np.sqrt(S_t.shape[0]))
        S_t = S_t.reshape(N,N)
    # N is the number of nodes
    N = S_t.shape[0]
    if model_type == "SEM":
        if Sigma_x is None:
            Sigma_x = np.eye(N) * noise_variance
        # Structural Equation Model
        # random generate noise
        # e_t = np.random.normal(0, np.sqrt(noise_variance), N).reshape(-1,1)
        # # x_t is (I - S_t)^-1 * e_t
        # x_t = np.dot(np.linalg.pinv(np.eye(N) - S_t), e_t) 
        Sigma_t = np.linalg.pinv(np.eye(N) - S_t) @ Sigma_x @ np.linalg.pinv(np.eye(N) - S_t).T
        x_t = np.random.multivariate_normal(np.zeros(N), Sigma_t).reshape(-1,1)
        # use pinv???
        return x_t
    if model_type == "GGM":
        Sigma_t = np.linalg.inv(S_t)
        x_t = np.random.multivariate_normal(np.zeros(N), Sigma_t).reshape(-1,1)
        
        return x_t
    if model_type == "SBM":
        Sigma_t = np.linalg.pinv(S_t) + np.eye(N) * noise_variance
        x_t = np.random.multivariate_normal(np.zeros(N), Sigma_t).reshape(-1,1)
        return x_t
    
    if model_type == "h_poly":
        h_S = h(S_t, coefficients)
        if Sigma_x is not None:
            Sigma_t = h_S @ Sigma_x @ h_S.T
        else:
            Sigma_t = h_S @ h_S.T * noise_variance
        x_t = np.random.multivariate_normal(np.zeros(N), Sigma_t).reshape(-1,1)
        # print(x_t.shape)
        # print(mu_x.shape)
        # print(h_S.shape)
        x_t += h_S @ mu_x
        return x_t