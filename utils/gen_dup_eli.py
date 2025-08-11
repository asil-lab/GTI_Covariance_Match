import numpy as np

# def gen_dup_eli(N, only_upper = True):
#     # Calculate N_square assuming N is the dimension of the original square matrix
#     N_square = N * N
#     if only_upper:
#         # Initialize E with zeros, where the number of rows is N choose 2 (combinations of two elements from N, without repetition)
#         E = np.zeros((int(N * (N - 1) / 2), N_square))
#         k = 0
#         for i in range(N):
#             for j in range(i + 1, N):
#                 # Set the element at the calculated index to 1
#                 E[k, int(i * N + j)] = 1
#                 k += 1
        
#         # Calculate the pseudo-inverse of E
#         # D = np.linalg.pinv(E)
#         # pseudo-inverse is a wrong way 
#         D = np.zeros((N_square, int(N*(N-1)/2)))
#         k = 0
#         for i in range(N):
#             for j in range(i+1,N):
#                 # E[k,int(j*N+i)] = 1/2
#                 # E[k,int(i*N+j)] = 1
#                 D[int(i*N+j),k] = 1
#                 D[int(j*N+i),k] = 1
#                 k += 1
#     else:
#         E = np.zeros((int(N * (N + 1) / 2), N_square))       
#         k = 0
#         for i in range(N):
#             for j in range(i, N):
#                 # Set the element at the calculated index to 1
#                 E[k, int(i * N + j)] = 1
#                 k += 1
        
#         # Calculate the pseudo-inverse of E
#         # D = np.linalg.pinv(E)
#         # pseudo-inverse is a wrong way 
#         D = np.zeros((N_square, int(N*(N+1)/2)))
#         k = 0
#         for i in range(N):
#             for j in range(i,N):
#                 # E[k,int(j*N+i)] = 1/2
#                 # E[k,int(i*N+j)] = 1
#                 D[int(i*N+j),k] = 1
#                 D[int(j*N+i),k] = 1
#                 k += 1    
    
#     return D, E

def gen_dup_eli(N, only_upper = True):
    # Calculate N_square assuming N is the dimension of the original square matrix
    N_square = N * N
    if only_upper:
        # Initialize E with zeros, where the number of rows is N choose 2 (combinations of two elements from N, without repetition)
        E = np.zeros((int(N * (N - 1) / 2), N_square))
        k = 0
        for i in range(N):
            for j in range(i + 1, N):
                # Set the element at the calculated index to 1
                E[k, int(i * N + j)] = 1
                k += 1
        
        # Calculate the pseudo-inverse of E
        # D = np.linalg.pinv(E)
        # pseudo-inverse is a wrong way 
        D = np.zeros((N_square, int(N*(N-1)/2)))
        k = 0
        for i in range(N):
            for j in range(i+1,N):
                # E[k,int(j*N+i)] = 1/2
                # E[k,int(i*N+j)] = 1
                D[int(i*N+j),k] = 1
                D[int(j*N+i),k] = 1
                k += 1
    else:
        E = np.zeros((int(N * (N + 1) / 2), N_square))       
        k = 0
        for i in range(N):
            for j in range(i, N):
                # Set the element at the calculated index to 1
                E[k, int(i * N + j)] = 1
                k += 1
        
        # Calculate the pseudo-inverse of E
        # D = np.linalg.pinv(E)
        # pseudo-inverse is a wrong way 
        D = np.zeros((N_square, int(N*(N+1)/2)))
        k = 0
        for i in range(N):
            for j in range(i,N):
                # E[k,int(j*N+i)] = 1/2
                # E[k,int(i*N+j)] = 1
                D[int(i*N+j),k] = 1
                D[int(j*N+i),k] = 1
                k += 1    
    
    return D, E