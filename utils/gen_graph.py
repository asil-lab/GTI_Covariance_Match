from pygsp import graphs, filters
import pygsp
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
# from filterpy.kalman import KalmanFilter
from tqdm import tqdm
from .gen_dup_eli import *

## generate graph

def gen_random_graph(num_node = 5, num_edge = 5, mode = 'random_positive', seed = None):
    '''
    Generate a random graph with num_node nodes and num_edge edges
    param: num_node: number of nodes
    param: num_edge: number of edges
    param: mode: 'sparse_positive': random positive weight on sparse edges
                 'random_positive': random positive weight on all edges
    '''
    # seed = 0
    # np.random.seed(seed)
    if mode == "erdos_renyi":
        p = num_edge/(num_node)
        G = nx.erdos_renyi_graph(num_node, p, seed=seed)
        S = nx.adjacency_matrix(G).todense()
        # if I-S is not full rank, regenerate
        max_iter = 1000
        for i in range(max_iter):
            if np.linalg.matrix_rank(np.eye(num_node)-S) == num_node:
                break
            else:
                G = nx.erdos_renyi_graph(num_node, p)
                S = nx.adjacency_matrix(G).todense()
        
        return G
    
    if mode == 'sparse_real_rankN-3':
        # set seed for reproducibility
        # seed = 0
        # np.random.seed(seed)
        for i in range(10000):
            G = nx.gnm_random_graph(num_node,num_edge)
            # change weight to be random number if connected
            for u,v,w in G.edges(data=True):
                # random positive real number
                G[u][v]['weight'] = (np.random.rand()-0.5)*0.5
                while abs(G[u][v]['weight']) < 0.01:
                    G[u][v]['weight'] = (np.random.rand()-0.5)*0.5
            # if every node has an edge, break
            if all([G.degree(node) > 0 for node in G.nodes]):
                # if graph has rank N-2, break
                if np.linalg.matrix_rank(nx.adjacency_matrix(G).todense()) == num_node-3:
                    break
            
        if all([G.degree(node) > 0 for node in G.nodes]):
            # print('Found a graph with all nodes connected')
            pass
        else:
            print('No graph is found')
        return G
    
    if mode == 'sparse_undir_real':
        # set seed for reproducibility
        # seed = 0
        # np.random.seed(seed)
        for i in range(10000):
            G = nx.gnm_random_graph(num_node,num_edge)
            # change weight to be random number if connected
            for u,v,w in G.edges(data=True):
                # random positive real number
                G[u][v]['weight'] = (np.random.rand()-0.5)*2
                while abs(G[u][v]['weight']) < 0.1:
                    G[u][v]['weight'] = (np.random.rand()-0.5)*2
            # if every node has an edge, break
            if all([G.degree(node) > 0 for node in G.nodes]):
                break
            #     # if graph has rank N-2, break
            #     if np.linalg.matrix_rank(nx.adjacency_matrix(G).todense()) == num_node:
            #         break
            
        if all([G.degree(node) > 0 for node in G.nodes]):
            # print('Found a graph with all nodes connected')
            pass
        else:
            print('No graph is found')
        return G
    
    if mode == 'sparse_undir_positive':
        # set seed for reproducibility
        # seed = 0
        # np.random.seed(seed)
        for i in range(10000):
            G = nx.gnm_random_graph(num_node,num_edge)
            # change weight to be random number if connected
            for u,v,w in G.edges(data=True):
                # random positive real number
                G[u][v]['weight'] = (np.random.rand()-0.5)*2
                while (G[u][v]['weight']) < 0.1:
                    G[u][v]['weight'] = (np.random.rand()-0.5)*2
            # if every node has an edge, break
            if all([G.degree(node) > 0 for node in G.nodes]):
                break
            #     # if graph has rank N-2, break
            #     if np.linalg.matrix_rank(nx.adjacency_matrix(G).todense()) == num_node:
            #         break
            
        if all([G.degree(node) > 0 for node in G.nodes]):
            # print('Found a graph with all nodes connected')
            pass
        else:
            print('No graph is found')
        return G
    
    if mode == 'sparse_positive':
        G=nx.gnm_random_graph(num_node,num_edge)
        # change weight to be random number if connected
        for u,v,w in G.edges(data=True):
            # random positive real number
            G[u][v]['weight'] = np.random.rand()
        # nx.draw(G, with_labels=True)
        return G
    if mode == 'random_positive':
        num_edge = num_node*(num_node-1)/2
        G=nx.gnm_random_graph(num_node,num_edge)
        # change weight to be random number if connected
        for u,v,w in G.edges(data=True):
            # random positive real number
            G[u][v]['weight'] = np.random.rand()
        return G
    
    if mode == 'sparse_real':
        for i in range(10000):
            G = nx.gnm_random_graph(num_node,num_edge)
            # change weight to be random number if connected
            for u,v,w in G.edges(data=True):
                # random positive real number
                G[u][v]['weight'] = (np.random.rand()-0.5)*2
                # while abs(G[u][v]['weight']) < 0.1:
                #     G[u][v]['weight'] = (np.random.rand()-0.5)*2
            # if every node has an edge, break
            if all([G.degree(node) > 0 for node in G.nodes]):
                break
        # if all([G.degree(node) > 0 for node in G.nodes]):
        #     print('Found a graph with all nodes connected')
        # else:
        #     print('No graph is found')
        return G

    if mode == 'random_real':
        for i in range(1000):
            num_edge = num_node*(num_node-1)/2
            G = nx.gnm_random_graph(num_node,num_edge)
            # change weight to be random number if connected
            for u,v,w in G.edges(data=True):
                # random positive real number
                G[u][v]['weight'] = (np.random.rand()-0.5)*4
                while abs(G[u][v]['weight']) < 0.1:
                    G[u][v]['weight'] = (np.random.rand()-0.5)*4
            # if every node has an edge, break
            if all([G.degree(node) > 0 for node in G.nodes]):
                break
        if all([G.degree(node) > 0 for node in G.nodes]):
            print('Found a graph with all nodes connected')
        else:
            print('No graph is found')
        return G
    
    if mode == 'sparse_ones':
        G=nx.gnm_random_graph(num_node,num_edge)
        # change weight to be random number if connected
        for u,v,w in G.edges(data=True):
            # random positive real number
            G[u][v]['weight'] = 1
        return G
    
    if mode == 'sensor':
        # set seed for reproducibility
        seed = 42
        G = pygsp.graphs.Sensor(num_node, seed)
        W = G.W.todense()
        G = nx.from_numpy_array(W)

        return G
    
    if mode == 'DG':
        iter_max = 10000
        for i in range(iter_max):
            # print('Iter:', i)
            G = nx.DiGraph()
            G.add_nodes_from(range(num_node))

            # Possible edges
            possible_edges = [(u, v) for u in range(num_node) for v in range(num_node) if u != v]
            np.random.shuffle(possible_edges)
            
            edges_added = 0
            for u, v in possible_edges:
                if edges_added < num_edge: # and not nx.has_path(G, v, u):  # Check to avoid cycles
                    G.add_edge(u, v, weight=1)
                    edges_added += 1
            
            # if the graph has circle, break
            if not nx.is_directed_acyclic_graph(G):
                # if no node has in and out degree = 0, break
                if not any([G.in_degree(node) == 0 and G.out_degree(node) == 0 for node in G.nodes]):
                    # if I-S is invertible, break
                    I = np.eye(num_node)
                    S = nx.adjacency_matrix(G).todense()
                    if np.linalg.matrix_rank(I-S) == num_node:
                        break
        return G

    if mode == 'DAG':
        iter_max = 10000
        for i in range(iter_max):
            # print('Iter:', i)
            G = nx.DiGraph()
            G.add_nodes_from(range(num_node))

            # Possible edges
            possible_edges = [(u, v) for u in range(num_node) for v in range(num_node) if u != v]
            np.random.shuffle(possible_edges)
            
            edges_added = 0
            for u, v in possible_edges:
                if edges_added < num_edge: # and not nx.has_path(G, v, u):  # Check to avoid cycles
                    weight = (np.random.rand()-0.5)*2
                    while np.abs(weight) < 0.1:
                        weight = (np.random.rand()-0.5)*2
                    G.add_edge(u, v, weight=weight)
                    edges_added += 1
                    
            
            # if the graph has circle, break
            if nx.is_directed_acyclic_graph(G):
                break
        if nx.is_directed_acyclic_graph(G):
            print('Found a graph without cycle')
        else:
            print('No graph is found')
        return G
    

                    
    if mode == 'DG_real':

        iter_max = 10000
        for i in range(iter_max):
            # set random seed i
            # np.random.seed(i)
            # print('Iter:', i)
            G = nx.DiGraph()
            G.add_nodes_from(range(num_node))

            # Possible edges
            possible_edges = [(u, v) for u in range(num_node) for v in range(num_node) if u != v]
            np.random.shuffle(possible_edges)
            
            edges_added = 0
            for u, v in possible_edges:
                if edges_added < num_edge: # and not nx.has_path(G, v, u):  # Check to avoid cycles
                    # random number between -1 and 1 but abs > 0.5
                    weight = (np.random.rand()-0.5)*2
                    while abs(weight) < 0.1:
                        weight = (np.random.rand()-0.5)*2
                    G.add_edge(u, v, weight=weight)
                    edges_added += 1
            
            # if the graph has circle, break
            if not nx.is_directed_acyclic_graph(G):
                # if no node has in and out degree = 0, break
                if not any([G.in_degree(node) == 0 and G.out_degree(node) == 0 for node in G.nodes]):
                    # if I-S is invertible, break
                    I = np.eye(num_node)
                    S = nx.adjacency_matrix(G).todense()
                    if np.linalg.matrix_rank(I-S) == num_node:
                        break
                    
        # if no graph is found, print
        if not nx.is_directed_acyclic_graph(G):
            print('Found a graph with cycle')
        else:
            print('No graph is found')
        
        return G
    
    if mode == 'DG_test2':

        iter_max = 10000
        for i in range(iter_max):
            # set random seed i
            # np.random.seed(i)
            # print('Iter:', i)
            G = nx.DiGraph()
            G.add_nodes_from(range(num_node))

            # Possible edges
            possible_edges = [(u, v) for u in range(num_node) for v in range(num_node) if u != v]
            np.random.shuffle(possible_edges)
            
            edges_added = 0
            for u, v in possible_edges:
                if edges_added < num_edge: # and not nx.has_path(G, v, u):  # Check to avoid cycles
                    # random number between -1 and 1 but abs > 0.5
                    weight = (np.random.rand()-0.5)*2
                    while abs(weight) < 0.1:
                        weight = (np.random.rand()-0.5)*2
                    G.add_edge(u, v, weight=weight)
                    edges_added += 1
            
            # if the graph has circle, break
            if not nx.is_directed_acyclic_graph(G):
                # if no node has in and out degree = 0, break
                # if not any([G.in_degree(node) == 0 and G.out_degree(node) == 0 for node in G.nodes]):
                #     # if I-S is invertible, break
                I = np.eye(num_node)
                S = nx.adjacency_matrix(G).todense()
                if np.linalg.matrix_rank(I-S) == num_node:

                    break
                    
        # if no graph is found, print
        if not nx.is_directed_acyclic_graph(G):
            print('Found a graph with cycle')
        else:
            print('No graph is found')
        
        return G
    
    if mode == 'DG_real_small':

        iter_max = 10000
        for i in range(iter_max):
            # set random seed i
            # np.random.seed(i)
            # print('Iter:', i)
            G = nx.DiGraph()
            G.add_nodes_from(range(num_node))

            # Possible edges
            possible_edges = [(u, v) for u in range(num_node) for v in range(num_node) if u != v]
            np.random.shuffle(possible_edges)
            
            edges_added = 0
            for u, v in possible_edges:
                if edges_added < num_edge: # and not nx.has_path(G, v, u):  # Check to avoid cycles
                    # random number between -1 and 1 but abs > 0.5
                    weight = (np.random.rand()-0.5)*0.5
                    while abs(weight) < 0.1:
                        weight = (np.random.rand()-0.5)*0.5
                    G.add_edge(u, v, weight=weight)
                    edges_added += 1
            
            # if the graph has circle, break
            if not nx.is_directed_acyclic_graph(G):
                # if no node has in and out degree = 0, break
                if not any([G.in_degree(node) == 0 and G.out_degree(node) == 0 for node in G.nodes]):
                    # if I-S is invertible, break
                    I = np.eye(num_node)
                    S = nx.adjacency_matrix(G).todense()
                    if np.linalg.matrix_rank(I-S) == num_node:
                        break
                    
        # if no graph is found, print
        if not nx.is_directed_acyclic_graph(G):
            print('Found a graph with cycle')
        else:
            print('No graph is found')
        # print('test')
        return G

    if mode == 'DG_positive':
        iter_max = 10000
        for i in range(iter_max):
            # set random seed i
            # np.random.seed(i)
            # print('Iter:', i)
            G = nx.DiGraph()
            G.add_nodes_from(range(num_node))

            # Possible edges
            possible_edges = [(u, v) for u in range(num_node) for v in range(num_node) if u != v]
            np.random.shuffle(possible_edges)
            
            edges_added = 0
            for u, v in possible_edges:
                if edges_added < num_edge: # and not nx.has_path(G, v, u):  # Check to avoid cycles
                    # random number between -1 and 1 but abs > 0.5
                    weight = (np.random.rand())
                    G.add_edge(u, v, weight=weight)
                    edges_added += 1
            
            # if the graph has circle, break
            if not nx.is_directed_acyclic_graph(G):
                # if no node has in and out degree = 0, break
                if not any([G.in_degree(node) == 0 and G.out_degree(node) == 0 for node in G.nodes]):
                    # if I-S is invertible, break
                    I = np.eye(num_node)
                    S = nx.adjacency_matrix(G).todense()
                    if np.linalg.matrix_rank(I-S) == num_node:
                        break
                    
        # if no graph is found, print
        if not nx.is_directed_acyclic_graph(G):
            print('Found a graph with cycle')
        else:
            print('No graph is found')
        
        return G
    
    if mode == 'DG_negative':
        iter_max = 10000
        for i in range(iter_max):
            # set random seed i
            # np.random.seed(i)
            # print('Iter:', i)
            G = nx.DiGraph()
            G.add_nodes_from(range(num_node))

            # Possible edges
            possible_edges = [(u, v) for u in range(num_node) for v in range(num_node) if u != v]
            np.random.shuffle(possible_edges)
            
            edges_added = 0
            for u, v in possible_edges:
                if edges_added < num_edge: # and not nx.has_path(G, v, u):  # Check to avoid cycles
                    # random number between -1 and 1 but abs > 0.5
                    weight = (np.random.rand()) * -1
                    G.add_edge(u, v, weight=weight)
                    edges_added += 1
            
            # if the graph has circle, break
            if not nx.is_directed_acyclic_graph(G):
                # if no node has in and out degree = 0, break
                if not any([G.in_degree(node) == 0 and G.out_degree(node) == 0 for node in G.nodes]):
                    # if I-S is invertible, break
                    I = np.eye(num_node)
                    S = nx.adjacency_matrix(G).todense()
                    if np.linalg.matrix_rank(I-S) == num_node:
                        break
                    
        # if no graph is found, print
        if not nx.is_directed_acyclic_graph(G):
            print('Found a graph with cycle')
        else:
            print('No graph is found')
        
        return G

def get_adjacency_matrix(graph):
    # if the graph is a graph
    if isinstance(graph, nx.Graph):
        # get the adjacency matrix
        A = nx.adjacency_matrix(graph).todense()
    # if graph is gsp graph
    elif isinstance(graph, pygsp.graphs.Graph):
        A = graph.W.todense()
        # A to array
        A = np.array(A)
    else:
        A = graph
    return A

# stable plot G
def plot_graph(G, pos = None, if_save = False, save_path = None, scale = None, labels = None):
    # if pos == None:
    #     pos = nx.spring_layout(G, seed=42)
    #     pos = nx.circular_layout(G)
    # nx.draw(G, pos, with_labels=True)
    # edge_labels = nx.get_edge_attributes(G, 'weight')
    # # get 3 digits after the comma
    # edge_labels = {k: "{:.2f}".format(v) for k, v in edge_labels.items()}
    # nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

    # plt.show()
    
    # if G is not a graph
    if not isinstance(G, nx.Graph):
        G = nx.from_numpy_array(G)
    
    if pos == None:
        pos = nx.circular_layout(G)
    plt.figure(figsize=(5, 5))
    # circular layout
    pos = nx.circular_layout(G)
    edges = G.edges()
    weights = [G[u][v]['weight'] for u,v in edges]
    # nx.draw(G, pos, with_labels=True, width=np.abs(weights)*5)
    if scale is None:
        scale = 3
    else:
        scale = scale
    # edge_colors = ['blue' if G[u][v]['weight'] > 0 else 'red' for u, v in G.edges()]
    # edge_colors = ['darkgreen' if G[u][v]['weight'] > 0 else 'darkviolet' for u, v in G.edges()]
    # light green for positive, light red for negative
    # edge_colors = ['skyblue' if G[u][v]['weight'] > 0 else 'lightcoral' for u, v in G.edges()]
    # edge_colors = ['black' if G[u][v]['weight'] > 0 else 'lightcoral' for u, v in G.edges()]
    
    # nx.draw(G, pos, with_labels=True, width=np.abs(weights)*scale,
    # node_color='skyblue', node_size=1000, font_size=15, font_color='darkred')
    # positve weight use black, negative weight use red
    # nx.draw(G, pos, with_labels=True, edge_color=edge_colors, width=np.abs(weights)*scale,
    #     node_color='skyblue', node_size=1000, font_size=15, font_color='darkred')

    nx.draw(G, pos, with_labels=True, width=np.abs(weights)*scale,
        node_color='skyblue', node_size=1000, font_size=15, font_color='darkred')
    return pos
def plot_graph(G, pos=None, if_save=False, save_path=None, scale=None, labels=None):
    # If G is an adjacency matrix (NumPy array), convert it to a NetworkX graph
    if not isinstance(G, nx.Graph):
        G = nx.from_numpy_array(G)

    # Use a circular layout by default
    if pos is None:
        pos = nx.circular_layout(G)

    plt.figure(figsize=(5, 5))

    edges   = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]

    # Default scale factor for edge widths
    if scale is None:
        scale = 3

    # Draw the graph without labels (we'll add them manually)
    nx.draw(
        G, pos, with_labels=False,
        width=np.abs(weights) * scale,
        node_color='skyblue', node_size=1000
    )
    # print(labels)
    # If no custom labels are provided, fall back to numeric node IDs
    if labels is None:
        labels = {n: n for n in G.nodes()}
    else:
        labels = {n: labels[n] for n in G.nodes()}
        
    # print(labels)
    # Overlay custom node labels
    nx.draw_networkx_labels(
        G, pos, labels=labels,
        font_size=15, font_color='darkred'
    )

    # Optionally save the figure
    if if_save and save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)

    plt.show()
    return pos

def solve_s(S):
    N = S.shape[0]
    D,E = gen_dup_eli(N)
    I = np.eye(N)
    Sigma_X = np.linalg.pinv(I-S) @ np.linalg.pinv(I-S)
    sigma_x = (Sigma_X).reshape(-1,1)
    Q = np.kron(Sigma_X, I)
    # D.T @ Q @ D @ s = D.T @ sigma_x
    # solve for s
    s_half = (np.linalg.inv(D.T @ Q @ D) @ D.T @ sigma_x).reshape(-1)
    # s_half = (np.linalg.pinv(Q @ D) @ sigma_x).reshape(-1)
    s_full = D @ s_half
    # s_full = (np.linalg.pinv(D.T @ Q) @ D.T @ sigma_x).reshape(-1)
    S_est = s_full.reshape(N,N)
    return S_est

def find_all_cycles(G, source=None, cycle_length_limit=None):
    """forked from networkx dfs_edges function. Assumes nodes are integers, or at least
    types which work with min() and > ."""
    if source is None:
        # produce edges for all components
        nodes=[i[0] for i in nx.connected_components(G)]
    else:
        # produce edges for components with source
        nodes=[source]
    # extra variables for cycle detection:
    cycle_stack = []
    output_cycles = set()
    
    def get_hashable_cycle(cycle):
        """cycle as a tuple in a deterministic order."""
        m = min(cycle)
        mi = cycle.index(m)
        mi_plus_1 = mi + 1 if mi < len(cycle) - 1 else 0
        if cycle[mi-1] > cycle[mi_plus_1]:
            result = cycle[mi:] + cycle[:mi]
        else:
            result = list(reversed(cycle[:mi_plus_1])) + list(reversed(cycle[mi_plus_1:]))
        return tuple(result)
    
    for start in nodes:
        if start in cycle_stack:
            continue
        cycle_stack.append(start)
        
        stack = [(start,iter(G[start]))]
        while stack:
            parent,children = stack[-1]
            try:
                child = next(children)
                
                if child not in cycle_stack:
                    cycle_stack.append(child)
                    stack.append((child,iter(G[child])))
                else:
                    i = cycle_stack.index(child)
                    if i < len(cycle_stack) - 2: 
                      output_cycles.add(get_hashable_cycle(cycle_stack[i:]))
                
            except StopIteration:
                stack.pop()
                cycle_stack.pop()
    
    return [list(i) for i in output_cycles]