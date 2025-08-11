from .gen_graph import *
from .gen_signal import *
from .time_shift import *


def para_init_trivial(locals_dict):
    # Initialize parameters
    if 'N' not in locals_dict:
        N = 28  # number of nodes
        M = 60  # number of edges
        T = 10000  # time steps
        p = 0.01
    else:
        N = locals_dict['N']
        T = locals_dict['T']
        M = locals_dict['M']
    
    noise_variance_obs = locals_dict.get('noise_variance_obs', 1)
    noise_variance_ts = 0.0

    # Generate or get existing graph
    graph_mode = locals_dict.get('graph_mode', 'sparse_ones')
    
    G = gen_random_graph(N, M, mode=graph_mode)
    
    pos = plot_graph(G)
    S_0 = get_adjacency_matrix(G)

    nodes_double = locals_dict.get('nodes_double', None)
    # Generate shift matrices and shifted graphs
    condition = locals_dict.get('condition', 'trivial')
    model_scenario = locals_dict.get('model_scenario', 'SEM')
    
    
    

    if model_scenario == "h_poly":
        poly_order = locals_dict.get('poly_order', 2)
        # coefficients = generate_coefficients(poly_order)
        
    # get coefficients
    coefficients = locals_dict.get('coefficients', None)
    if coefficients is None:
        poly_order = locals_dict.get('poly_order', 2)
        coefficients = (np.random.rand(poly_order+1)-0.5)*10
        # scale = [10**-(poly_order-k) for k in range(poly_order+1)]
        scales = np.zeros(poly_order+1)

        # scale = [2**(poly_order-k) for k in range(poly_order+1)]
        
        # for k in range(poly_order+1):
        #     current_order = k/2 - np.abs(poly_order - k/2)
        #     current_scale = 2**(current_order)
        #     scales[k] = current_scale

        # coefficients = coefficients*scales
        
        # for k in range(poly_order+1):
        #     current_order = poly_order - k
        #     current_scale = 10**(current_order)
        #     current_scale /= 10**poly_order
        #     scales[k] = current_scale
            
        # coefficients = coefficients*scales
    
    # load C_x and mu_x
    # C_x = locals_dict.get('C_x', None)
    Sigma_x = locals_dict.get('Sigma_x')
    if Sigma_x is None:
        Sigma_x = locals_dict.get('C_x', None)

    mu_x = locals_dict.get('mu_x', None)
    if mu_x is None:
        mu_x = np.zeros((N, 1))
    
    # Generate or fetch signals
    y_list = [gen_signal_from_graph(S_0,
                                    model_type = model_scenario , 
                                    noise_variance=noise_variance_obs,
                                    coefficients=coefficients,
                                    Sigma_x = Sigma_x,
                                    mu_x = mu_x
                                    ) 
              for t in range(T)]
    
    # Package all relevant variables in a dictionary for return
    return {
        'N': N,
        'N_square': N**2,
        'T': T,
        'G': G,
        'S_0': S_0,
        # 'shift_matrices': shift_matrices,
        # 's_list': s_list,
        'y_list': y_list,
        'noise_variance_obs': noise_variance_obs,
        'noise_variance_ts': noise_variance_ts,
        'coefficients': coefficients
        
    }


def para_init(locals_dict):
    # Initialize parameters
    if 'N' not in locals_dict:
        N = 28  # number of nodes
        M = 60  # number of edges
        T = 10000  # time steps
        p = 0.01
    else:
        N = locals_dict['N']
        T = locals_dict['T']
        M = locals_dict['M']
    
    noise_variance_obs = locals_dict.get('noise_variance_obs', 1)
    noise_variance_ts = 0.0

    # Generate or get existing graph
    graph_mode = locals_dict.get('graph_mode', 'sparse_ones')
    
    G = gen_random_graph(N, M, mode=graph_mode)
    
    pos = plot_graph(G)
    S_0 = get_adjacency_matrix(G)

    nodes_double = locals_dict.get('nodes_double', None)
    # Generate shift matrices and shifted graphs
    condition = locals_dict.get('condition', 'trivial')
    model_scenario = locals_dict.get('model_scenario', 'SEM')
    
    
    if 'unknown' in condition:
        shift_matrices_true = gen_shift_matrices(S_0, 
                                            shift_steps=T, 
                                            shift_mode=condition, 
                                            double_node_idx=nodes_double)
        s_list = linear_shift_graph_multi(S_0, shift_matrices_true)
        shift_matrices = gen_shift_matrices(S_0, 
                                shift_steps=T, 
                                shift_mode='trivial', 
                                double_node_idx=nodes_double)
    elif condition == "piecewise" or condition == "double_weights":
        
        shift_matrices = gen_shift_matrices(S_0, 
                                            shift_steps=T, 
                                            shift_mode=condition, 
                                            double_node_idx=nodes_double)
        s_list = linear_shift_graph_multi(S_0, shift_matrices)
    elif condition == "smooth":

        shift_matrices = gen_shift_matrices(S_0, 
                                            shift_steps=T, 
                                            shift_mode=condition, 
                                            double_node_idx=nodes_double)
        s_list = linear_shift_graph_multi(S_0, shift_matrices)     
    elif condition == "trivial":

        shift_matrices = gen_shift_matrices(S_0, 
                                            shift_steps=T, 
                                            shift_mode=condition, 
                                            double_node_idx=nodes_double)
        s_list = linear_shift_graph_multi(S_0, shift_matrices)         

    if model_scenario == "h_poly":
        poly_order = locals_dict.get('poly_order', 2)
        # coefficients = generate_coefficients(poly_order)
        
    # get coefficients
    coefficients = locals_dict.get('coefficients', None)
    if coefficients is None:
        coefficients = (np.random.rand(poly_order+1)-0.5)*10
        # scale = [10**-(poly_order-k) for k in range(poly_order+1)]
        scales = np.zeros(poly_order+1)

        # scale = [2**(poly_order-k) for k in range(poly_order+1)]
        
        # for k in range(poly_order+1):
        #     current_order = k/2 - np.abs(poly_order - k/2)
        #     current_scale = 2**(current_order)
        #     scales[k] = current_scale

        # coefficients = coefficients*scales
        
        # for k in range(poly_order+1):
        #     current_order = poly_order - k
        #     current_scale = 10**(current_order)
        #     current_scale /= 10**poly_order
        #     scales[k] = current_scale
            
        # coefficients = coefficients*scales
    
    # load C_x and mu_x
    # C_x = locals_dict.get('C_x', None)
    Sigma_x = locals_dict.get('Sigma_x')
    if Sigma_x is None:
        Sigma_x = locals_dict.get('C_x', None)
    mu_x = locals_dict.get('mu_x', None)
    if mu_x is None:
        mu_x = np.zeros((N, 1))
    
    # Generate or fetch signals
    y_list = [gen_signal_from_graph(s_list[t+1],
                                    model_type = model_scenario , 
                                    noise_variance=noise_variance_obs,
                                    coefficients=coefficients,
                                    Sigma_x = Sigma_x,
                                    mu_x = mu_x
                                    ) 
              for t in range(T)]
    
    # Package all relevant variables in a dictionary for return
    return {
        'N': N,
        'N_square': N**2,
        'T': T,
        'G': G,
        'S_0': S_0,
        'shift_matrices': shift_matrices,
        's_list': s_list,
        'y_list': y_list,
        'noise_variance_obs': noise_variance_obs,
        'noise_variance_ts': noise_variance_ts,
        'coefficients': coefficients
        
    }


# def para_init(locals_dict):
#     # Initialize parameters
#     if 'N' not in locals_dict:
#         N = 28  # number of nodes
#         M = 60  # number of edges
#         T = 10000  # time steps
#         p = 0.01
#     else:
#         N = locals_dict['N']
#         T = locals_dict['T']
#         M = locals_dict['M']
    
#     noise_variance_obs = 1
#     noise_variance_ts = 0.0

#     # Generate or get existing graph
#     if 'G' not in locals_dict:
#         G = gen_random_graph(N, M, mode='sparse_real')
#         pos = plot_graph(G)
#         S_0 = get_adjacency_matrix(G)
#     else:
#         G = locals_dict['G']
#         S_0 = get_adjacency_matrix(G)
    
#     # Generate shift matrices and shifted graphs
#     if 'shift_matrices' not in locals_dict:
#         condition = locals_dict.get('condition', 'trivial')
#         if 'unknown' in condition:
#             nodes_double = locals_dict.get('nodes_double', [])
#             shift_matrices_true = gen_shift_matrices(S_0, 
#                                                 shift_steps=T, 
#                                                 shift_mode=condition, 
#                                                 double_node_idx=nodes_double)
#             s_list = linear_shift_graph_multi(S_0, shift_matrices_true)
#             shift_matrices = gen_shift_matrices(S_0, 
#                                     shift_steps=T, 
#                                     shift_mode='trivial', 
#                                     double_node_idx=nodes_double)
#         elif condition == "piecewise" or condition == "double_weights":
#             nodes_double = locals_dict.get('nodes_double', [])
#             shift_matrices = gen_shift_matrices(S_0, 
#                                                 shift_steps=T, 
#                                                 shift_mode=condition, 
#                                                 double_node_idx=nodes_double)
#             s_list = linear_shift_graph_multi(S_0, shift_matrices)
#         elif condition == "smooth":
#             nodes_double = locals_dict.get('nodes_double', [])
#             shift_matrices = gen_shift_matrices(S_0, 
#                                                 shift_steps=T, 
#                                                 shift_mode=condition, 
#                                                 double_node_idx=nodes_double)
#             s_list = linear_shift_graph_multi(S_0, shift_matrices)     
#         elif condition == "trivial":
#             nodes_double = locals_dict.get('nodes_double', [])
#             shift_matrices = gen_shift_matrices(S_0, 
#                                                 shift_steps=T, 
#                                                 shift_mode=condition, 
#                                                 double_node_idx=nodes_double)
#             s_list = linear_shift_graph_multi(S_0, shift_matrices)         
#     else:
#         shift_matrices = locals_dict['shift_matrices']
#         s_list = locals_dict['s_list']
    
#     # Generate or fetch signals
#     if 'Xs' not in locals_dict:
#         x_list = [gen_signal_from_graph(s_list[t+1], noise_variance=noise_variance_obs) for t in range(T)]
#     else:
#         Xs = locals_dict['Xs']
#         x_list = [Xs[:, col_idx].reshape(-1, 1) for col_idx in range(Xs.shape[1])]
    
#     # Package all relevant variables in a dictionary for return
#     return {
#         'N': N,
#         'N_square': N**2,
#         'T': T,
#         'G': G,
#         'S_0': S_0,
#         'shift_matrices': shift_matrices,
#         's_list': s_list,
#         'x_list': x_list,
#         'noise_variance_obs': noise_variance_obs,
#         'noise_variance_ts': noise_variance_ts
#     }