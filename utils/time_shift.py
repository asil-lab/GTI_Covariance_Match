from pygsp import graphs, filters
import pygsp
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from filterpy.kalman import KalmanFilter
from tqdm import tqdm

# time shift

def linear_shift_graph(S, shift_matrix):
    '''
    S: the matrix or vector expressing the S
    shift_matrix: the matrix expressing the shift
    '''

    s = S.reshape(-1,1)
    # shift the graph
    graph_new = shift_matrix @ s
    return graph_new

def linear_shift_graph_multi(S, shift_matrix_list):
    '''
    S: the initial graph, matrix form or vector form
    shift_matrix_list: the list of shift matrix
    '''

    s = S.reshape(-1,1)
    shift_steps = len(shift_matrix_list)
    graph_list = []
    graph_list.append(s)
    
    for i in range(shift_steps):
        graph_next = linear_shift_graph(graph_list[-1], shift_matrix_list[i])
        graph_list.append(graph_next)
        
    return graph_list

def gen_shift_matrices(S_0, shift_steps = 10, shift_mode = "double_weights", double_node_idx = None):
    '''
    S_0: the matrix expressing the graph
    shift_steps: the number of steps to shift the S
    shift_mode: the mode of the shift can be 
        "double_weights": double the weights of the edges of the selected nodes
        "trivial": do nothing
                
        ... ??? tbd
                
    '''
    # convert S to vector expression
    # s = S.reshape(-1,1)
    N = S_0.shape[0]
    N_square = N**2
    if shift_mode == "double_weights" or shift_mode == "piecewise" or shift_mode == "piecewise_unknown":
        shift_start = shift_steps // 2
        shift_matrices = []
        for step in range(shift_steps):
            # identity matrix
            if step == shift_start:
                shift_matrix = np.eye(N_square)
                # random select N/2 nodes
                if double_node_idx is None:
                    double_node_idx = np.random.choice(N, N//2, replace=False)
                # which edge to double
                # double_edge_idx = []
                # for i in double_node_idx:
                #     for j in double_node_idx:
                #         if i != j:
                #             edge_index = i * N + j
                #             double_edge_idx.append(edge_index)
                # faster way to get the double_edge_idx
                i_indices, j_indices = np.meshgrid(double_node_idx, double_node_idx, indexing='ij')
                double_edge_idx = i_indices.ravel() * N + j_indices.ravel()
                double_edge_idx = double_edge_idx[i_indices.ravel() != j_indices.ravel()]
                shift_matrix[double_edge_idx, double_edge_idx] = 2
                print(f"The selected nodes are {double_node_idx}")
                shift_matrices.append(shift_matrix)
            else:
                shift_matrix = np.eye(N_square)
                shift_matrices.append(shift_matrix)
    if shift_mode == "trivial":
        shift_matrices = [np.eye(N_square) for i in range(shift_steps)]
        
    if shift_mode == "smooth":
        shift_matrices = []
        
        
        for t in range(1, shift_steps + 1):
            # init
            evolution_matrix = np.eye(N_square)
            
            for i in range(N):
                for j in range(N):
                    # evolution in time
                    if t==1:
                        evolution_factor = (1 + np.exp(-0.01 * (i+1) * (j+1) * t))
                    else:
                        evolution_factor = (1 + np.exp(-0.01 * (i+1) * (j+1) * t))/(1 + np.exp(-0.01 * (i+1) * (j+1) * (t-1)))
                    
                    evolution_matrix[i * N + j, i * N + j] = evolution_factor
            shift_matrices.append(evolution_matrix)
        
    return shift_matrices