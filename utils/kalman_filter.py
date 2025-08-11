
import numpy as np
from tqdm import tqdm
from .gen_graph import *
from .gen_signal import *
from .time_shift import *
from .gen_dup_eli import *

def upper_trig_pairs(N):
    """
    Generate a matrix with N*(N-1)/2 rows and 2 columns.
    Each row represents a pair of indices corresponding to the elements in the upper triangular part of an NxN matrix
    (excluding the diagonal), and their symmetric position in the lower triangular part.
    
    :param N: Dimension of the square matrix.
    :return: A matrix of size (N*(N-1)/2) by 2, where each row contains a pair of indices.
    """
    # Initialize an empty list to hold the pairs
    pairs = []
    
    # Iterate over the rows of the matrix
    for i in range(N):
        # Iterate over the columns of the matrix
        for j in range(i+1, N):  # Start from i+1 to exclude the diagonal and get the upper triangular part
            # Add the pair (upper triangular element, symmetric lower triangular element)
            pairs.append([i*N + j, j*N + i])
    
    pairs = np.array(pairs)
    
    return pairs

def sym_trans(transition_matrix, observation_matrix, sym_idx):
    # take cols of the transition matrix
    transition_matrix_sym = transition_matrix[:,sym_idx[:,0]]
    transition_matrix_sym = transition_matrix_sym[sym_idx[:,0],:]
    # take rows of the state
    # state_sym = state[sym_idx[:,0]]
    # take cols of the observation matrix
    observation_matrix_sym = (observation_matrix[:,sym_idx[:,0]] + observation_matrix[:,sym_idx[:,1]]) 
    return transition_matrix_sym, observation_matrix_sym

def remove_diag(obs_matrix, pred_state, pred_corr, diag_loc):
    '''
    remove the diagonal elements of the observation matrix and the predicted state
    '''
    # obs_matrix = np.delete(obs_matrix, diag_loc, axis = 0)
    obs_matrix = np.delete(obs_matrix, diag_loc, axis = 1)
    pred_state = np.delete(pred_state, diag_loc, axis = 0)
    pred_corr = np.delete(pred_corr, diag_loc, axis = 0)
    pred_corr = np.delete(pred_corr, diag_loc, axis = 1)
    return obs_matrix, pred_state, pred_corr

def recover_diag(pred_state, pred_corr, diag_loc_after):
    '''
    recover the diagonal elements of the predicted state
    '''
    # convert diag_loc_after to diag_loc
    diag_loc = [loc-i for i, loc in enumerate(diag_loc_after)]
    pred_state = np.insert(pred_state, diag_loc, 0, axis = 0)
    pred_corr = np.insert(pred_corr, diag_loc, 0, axis = 0)
    pred_corr = np.insert(pred_corr, diag_loc, 0, axis = 1)
    
    return pred_state , pred_corr

def predict(transition_matrix, state_estimate, estimate_covariance, process_noise_covariance):
    """
    Prediction stage of the Kalman Filter.
    transition_matrix: State transition matrix (A)
    state_estimate: Current state estimate (\hat{x}(n-1|n-1))
    estimate_covariance: Current estimate error covariance (P(n-1|n-1))
    process_noise_covariance: Process noise covariance (Qw)
    Returns updated state estimate and error covariance for the prediction stage.
    """
    # Map to provided notation
    A = transition_matrix
    x = state_estimate
    P = estimate_covariance
    Qw = process_noise_covariance

    # print(f"A shape is {A.shape}")
    # print(f"x shape is {x.shape}")
    # Predicted state estimate
    x_pred = np.dot(A, x)
    # Predicted estimate error covariance
    
    # print(A)
    # print(P)
    
    # print(Qw)
    
    P_pred = A @ P @ A.T + Qw

    # print(P_pred)
    return x_pred, P_pred

def update(observation_matrix, predicted_state, predicted_covariance, observation, observation_noise_covariance):
    """
    Correction (Update) stage of the Kalman Filter.
    observation_matrix: Observation matrix (C)
    predicted_state: Predicted state estimate (\hat{x}(n|n-1))
    predicted_covariance: Predicted estimate error covariance (P(n|n-1))
    observation: Observation vector (y(n))
    observation_noise_covariance: Observation noise covariance (Qv)
    Returns the updated state estimate and error covariance after incorporating the observation.
    """
    # Map to provided notation
    C = observation_matrix
    x_pred = predicted_state
    P_pred = predicted_covariance
    y = observation
    Qv = observation_noise_covariance

    # print(f"C shape is {C.shape}")
    # print(f"x_pred shape is {x_pred.shape}")
    # print(f"P_pred shape is {P_pred.shape}")
    # print(f"Qv shape is {Qv.shape}")
    
    
    # Kalman gain
    S = np.dot(C, np.dot(P_pred, C.T)) + Qv #-0.02 # Innovation (residual) covariance
    K = np.dot(P_pred, np.dot(C.T, np.linalg.inv(S)))
    # Updated state estimate
    
    # print(f"K shape is {K.shape}")
    # print(f"C shape is {C.shape}")
    # print(f"x_pred shape is {x_pred.shape}")
    # print(f"y shape is {y.shape}")
    
    x_update = x_pred + np.dot(K, (y - np.dot(C, x_pred)))
    # Updated estimate error covariance
    I = np.eye(K.shape[0])  # Identity matrix of appropriate size
    P_update = np.dot((I - np.dot(K, C)), P_pred)

    return x_update, P_update, K


def projection_matrix(x, C):
    # project x to the null space of C
    # proj matrix
    U, S, Vt = np.linalg.svd(C)
    # rank = np.sum(S > 1e-4)
    rank = S.shape[0]-1
    # _C = np.dot(U[:, :rank], np.dot(np.diag(S[:rank]), Vt[:rank, :]))
    # P = np.eye(x.shape[0]) - _C.T @ np.linalg.pinv(_C @ _C.T) @ _C
    
    null_space = Vt[rank:].T
    P = null_space @ null_space.T
    
    return P


def kalman_init(N_obs, N_state, noise_variance_ts, noise_variance_obs):
    initial_state = np.ones((N_state, 1))
    initial_covariance = np.eye(N_state)
    process_noise_covariance = np.ones((N_state, N_state)) * noise_variance_ts
    observation_noise_covariance = np.eye(N_obs) * noise_variance_obs

    return initial_state, initial_covariance, process_noise_covariance, observation_noise_covariance




def Kalman_sym(N, T, x_list, s_list, shift_matrices , noise_variance_ts, noise_variance_obs):
    # Calculate the number of upper triangle elements (assumed state size)
    num_upper = N * (N - 1) // 2

    D, E = gen_dup_eli(N)
    
    # Initialize Kalman Filter parameters
    initial_state, initial_covariance, process_noise_covariance, observation_noise_covariance = kalman_init(
        N, num_upper, noise_variance_ts, noise_variance_obs)

    # Set up lists to store the results
    predicted_states = [initial_state]
    state_estimates = [initial_state]
    mses = []
    nses = []
    rmses = []
    Ks = []

    state_estimate_current = initial_state
    estimate_covariance_current = initial_covariance

    # Run the Kalman Filter over the time steps
    for t in tqdm(range(T)):
        observation_t = x_list[t]
        state_true = E @ s_list[t + 1]

        transition_matrix_t = shift_matrices[t]
        I_t = np.eye(N)
        observation_matrix = np.kron(observation_t.T, I_t)

        # Apply transformations to the matrices using E and D
        transition_matrix_t = E @ transition_matrix_t @ D
        observation_matrix = observation_matrix @ D

        # Predict the next state and covariance
        predicted_state, predicted_covariance = predict(
            transition_matrix_t, state_estimate_current, estimate_covariance_current, process_noise_covariance)

        # Update the state estimate and covariance based on the observation
        state_estimate_current, estimate_covariance_current, K = update(
            observation_matrix, predicted_state, predicted_covariance, observation_t, observation_noise_covariance)

        predicted_states.append(predicted_state)
        state_estimates.append(state_estimate_current)

        # Calculate errors
        mse = np.mean((D @ state_estimate_current - D @ state_true)**2)
        nse = mse / np.mean((D @ state_true)**2)
        rmses.append(np.sqrt(mse))
        mses.append(mse)
        nses.append(nse)
        Ks.append(K)
    
    return predicted_states, state_estimates, mses, nses, rmses