import matplotlib.pyplot as plt
import numpy as np

def box_plot(Ts, nses, file_name, data_folder):
    data = [nses[T] for T in Ts]

    # Transform data to logarithmic scale to avoid zero values
    log_data = [np.log10(np.array(d) + 1e-10) for d in data]  # Using numpy array operations to handle this

    # Create a plot
    plt.figure(figsize=(4, 3))

    # Plot boxplot with evenly spaced x-axis
    plt.boxplot(log_data, positions=range(len(Ts)), whis=1.0)

    # Set x-axis labels to actual values of Ts
    plt.xticks(range(len(Ts)), [f"{int(T):,}" for T in Ts])  # Formatting large numbers for better readability

    # Set y-axis labels to display as powers of 10

    
    # plt.gca().set_yticklabels([f"$10^{{{int(y)}}}$" for y in plt.gca().get_yticks()])
    # plt.gca().set_yticklabels([f"$10^{{{int(y)}}}$" for y in plt.gca().get_yticks()])

    plt.xlabel('Number of Samples')
    plt.ylabel('NSE')
    plt.grid(True)

    plt.tight_layout()
    plt.gca().set_yticklabels([f"$10^{{{int(y)}}}$" for y in plt.gca().get_yticks()])

    plt.gca().set_xticklabels([f" " if T != 10**int(np.log10(T)) else f"$10^{{{int(np.log10(T))}}}$" for T in Ts])
    plt.savefig(f'{data_folder}/{file_name}_boxplot.png')
    plt.show()

# def box_plot(Ts, nses, file_name, data_folder):
#     # Ts = [1e2, 5e2, 1e3, 5e3, 1e4, 5e4, 1e5, 5e5, 1e6]

#     data = [nses[T] for T in Ts]

#     # Transform data to logarithmic scale to avoid zero values
#     log_data = [np.log10(np.array(d)) for d in data]  # Using numpy array operations to handle this

#     # Create a plot
#     plt.figure(figsize=(5, 4))

#     # Plot boxplot with evenly spaced x-axis
#     plt.boxplot(log_data, positions=range(len(Ts)), whis=1.)

#     # Set x-axis labels to actual values of Ts
#     # plt.xticks(range(len(Ts)), [f"{int(T):,}" for T in Ts])  # Formatting large numbers for better readability
#     # change x axis label to be power of 10
#     # plt.gca().set_xticklabels([f"$10^{{{int(np.log10(T))}}}$" for T in Ts])
#     plt.gca().set_xticklabels([f"$5\\times10^{{{int(np.log10(T/5))}}}$" if T != 10**int(np.log10(T)) else f"$10^{{{int(np.log10(T))}}}$" for T in Ts])
#     plt.gca().set_xticklabels([f"$\\ $" if T != 10**int(np.log10(T)) else f"$10^{{{int(np.log10(T))}}}$" for T in Ts])
#     plt.gca().set_yticklabels([f"$10^{{{int(y)}}}$" for y in plt.gca().get_yticks()])
#     # Add labels and grid
#     plt.xlabel('Number of Samples')
#     plt.ylabel('Average NSE')
#     # plt.title('Boxplot of Normalized Square Error')

#     plt.grid(True)

#     # save the plot
#     # file_name = 'S_nse_vs_sample_sparse'
#     plt.savefig(f'{data_folder}/{file_name}_boxplot.png')

#     # Display the plot
#     plt.show()

def plot_nmse(nses,x = None):
    if x is None:
        plt.plot((nses))
        # log scale y
        plt.yscale("log")
        # add label 
        plt.xlabel("Time")
        plt.ylabel("Log Normalized Squared Error")
        # # y range
        # y_max = np.max(np.log10(nses))
        # y_min = np.min(np.log10(nses))
        # # set range to next 10
        # plt.ylim(10**np.floor(y_min),10**np.ceil(y_max))
        
    else:
        plt.plot(x,nses)
        plt.yscale("log")
        plt.xlabel("Time")
        plt.ylabel("Normalized Squared Error")
        
        
def calculate_nse(S,S_hat,normalize = False):
    s = S.reshape(-1)
    s_hat = S_hat.reshape(-1)
    # if s_hat is all zeros return 1
    if np.all(s_hat == 0):
        return 1
    if normalize:
        s = s/np.linalg.norm(s)
        s_hat = s_hat/np.linalg.norm(s_hat)
    nse = (np.linalg.norm(s_hat - s)/np.linalg.norm(s))**2
    return nse

# def plot_true_and_est_graph(S, S_hat,normalized_error = True, title = "Alberto's mothod (improved)", normalize_plot = False, save_file_name = 'img',plot_range=None):
    
#     s_est = S_hat.reshape(-1,1)
#     s = S.reshape(-1,1)
    
#     legend_normalize = ''
#     # if normalized_error:
#     #     legend_normalize = " (normalized)"
#     if normalize_plot:
#         s = s/np.linalg.norm(s)
#         s_est = s_est/np.linalg.norm(s_est)
        
#     N = int(np.sqrt(s_est.shape[0]))
#     if plot_range is None:
#         plot_range = range(min(400,N**2))
#     nse = calculate_nse(S,S_hat, normalize=normalized_error)

#     ax, fig = plt.subplots(figsize=(14, 5))
    

#     plt.plot(s[plot_range],alpha = 0.5)
#     plt.plot(s_est[plot_range],alpha=0.5)
    
#     # plt.title(f"NSE{legend_normalize}: {nse:.3e}")
#     plt.xlabel('Edge Index')
#     plt.ylabel('Edge Value')


#     # print(np.mean((s_baseline - s_list[1500])**2))
#     # legend
#     plt.legend(["True Graph", f"Estimated Graph{legend_normalize}"])
    
#     # save figure
#     plt.savefig(f"figs/{save_file_name}.png")


def plot_true_and_est_graph(S, S_hat,normalized_error = True, title = "Alberto's mothod (improved)", normalize_plot = False, save_file_name = 'img',plot_range=None):
    # print nse
    nse = calculate_nse(S,S_hat, normalize=normalized_error)
    print(f"Normalized Squared Error: {nse:.3e}")
    s_est = S_hat.reshape(-1,1)
    s = S.reshape(-1,1)
    
    legend_normalize = ''
    # if normalized_error:
    #     legend_normalize = " (normalized)"
    if normalize_plot:
        s = s/np.linalg.norm(s)
        s_est = s_est/np.linalg.norm(s_est)
        
    N = int(np.sqrt(s_est.shape[0]))
    if plot_range is None:
        plot_range = range(min(400,N**2))
    nse = calculate_nse(S,S_hat, normalize=normalized_error)

    ax, fig = plt.subplots(figsize=(8, 3))
    

    plt.plot(s[plot_range],alpha = 0.5,label='True Graph')
    plt.plot(s_est[plot_range],alpha=0.5,label='Estimated Graph')
    
    # plt.title(f"NSE{legend_normalize}: {nse:.3e}")
    plt.xlabel('Edge Index')
    plt.ylabel('Edge Weight')


    # print(np.mean((s_baseline - s_list[1500])**2))
    # legend
    plt.legend(["True Graph", f"Estimated Graph{legend_normalize}"])
    # layout
    plt.tight_layout()
    # save figure
    # plt.savefig(f"figs/{save_file_name}.png")