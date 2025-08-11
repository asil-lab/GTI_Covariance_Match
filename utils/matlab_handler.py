import numpy as np
import pandas as pd
import os
# import plot
import matplotlib.pyplot as plt
def calculate_errors_and_save(S_ts, S_ts_cvx, S_0, S_1, T, base_path, s_list = None):
    
    # get last folder of base_path
    base_cond = os.path.basename(os.path.normpath(base_path))
    conditions = [
        (f"{base_cond}_matlab", S_ts, [S_0, S_1]),
        (f"{base_cond}_cvx", S_ts_cvx, [S_0, S_1]),
        (f"{base_cond}_matlab_cvx", S_ts_cvx, S_ts)
    ]
    
    if base_cond == "smooth":
        conditions = [
            (f"{base_cond}_matlab", S_ts, s_list),
            (f"{base_cond}_cvx", S_ts_cvx, s_list),
        ]

    
    for condition_name, states_1, states_2 in conditions:
        rmses = []
        nses = []
        if len(states_2) == 2:
            # Handles the first two cases
            for t in range(T):
                S_t = states_1[t]
                reference = states_2[t // (T // 2)]
                rmse = np.sqrt(np.mean((S_t - reference) ** 2))
                nmse = np.linalg.norm(S_t - reference, 'fro')**2 / np.linalg.norm(reference, 'fro')**2
                rmses.append(rmse)
                nses.append(nmse)
            # new figure
            plt.figure()
            plt.semilogy(range(T), rmses, label='RMSE')
            
        else:
            # Handles the comparison between two state sets
            offset = len(states_2)-len(states_1)
            for t in range(T):
                # print(t)
                S_t1 = states_1[t].reshape(-1,1)
                S_t2 = states_2[t+offset].reshape(-1,1)
                rmse = np.sqrt(np.mean((S_t1 - S_t2) ** 2))
                nmse = np.linalg.norm(S_t1 - S_t2, 'fro')**2 / np.linalg.norm(S_t2, 'fro')**2
                rmses.append(rmse)
                nses.append(nmse)
            plt.figure()
            plt.semilogy(range(T), rmses, label='RMSE')
        
        df = pd.DataFrame({'Time': range(T), 'RMSE': rmses, 'NSE': nses})
        # Ensure the directory exists
        # save_path = f'{base_path}/results_{condition_name}.csv'
        save_path = os.path.join(base_path, f'results_{condition_name}.csv')
        df.to_csv(save_path, index=False)

# # Usage of the function
# base_path = 'data'  # Adjust the base path as needed
# calculate_errors_and_save(S_ts, S_ts_cvx, S_0, S_1, T, base_path)