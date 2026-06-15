import numpy as np
import pandas as pd
import scipy as sp
from scipy import stats
from scipy.stats import ttest_rel, norm
from scipy.spatial.distance import pdist, squareform
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests, fdrcorrection
from sklearn.neighbors import KernelDensity
import matplotlib.pyplot as plt
import bct
import os
import sys
import contextlib

import os
import contextlib

class suppress_output:
    def __enter__(self):
        self._stdout = open(os.devnull, 'w')
        self._stderr = open(os.devnull, 'w')
        self._redirect_out = contextlib.redirect_stdout(self._stdout)
        self._redirect_err = contextlib.redirect_stderr(self._stderr)
        self._redirect_out.__enter__()
        self._redirect_err.__enter__()

    def __exit__(self, *args):
        self._redirect_out.__exit__(*args)
        self._redirect_err.__exit__(*args)
        self._stdout.close()
        self._stderr.close()

def MU_results(X_A_mat, X_B_mat, ground_truth, cov_analysis=False):
    N, p, T = X_A_mat.shape

    if cov_analysis:
        A_mat = np.array([np.cov(X_A_mat[i]) for i in range(N)])
        B_mat = np.array([np.cov(X_B_mat[i]) for i in range(N)])
    else:
        A_mat = np.array([np.corrcoef(X_A_mat[i]) for i in range(N)])
        B_mat = np.array([np.corrcoef(X_B_mat[i]) for i in range(N)])

        # Fisher Z ONLY for correlation
        A_mat = fisher_z_transform(A_mat)
        B_mat = fisher_z_transform(B_mat)

    # Extract upper triangle
    A_vec = extract_upper_triangle(A_mat)
    B_vec = extract_upper_triangle(B_mat)
    
    # Paired t-test
    t_vals, p_vals = ttest_rel(A_vec, B_vec, axis=0)

    # FDR
    fdr_res, _ = fdrcorrection(p_vals, alpha=0.05, method='i')
    significant_edges = np.array(fdr_res, dtype=int)
   
    triu_indices = np.triu_indices(p, k=1)
    ground_truth_vec = ground_truth[triu_indices]

    TP_MU = np.sum((significant_edges == 1) & (ground_truth_vec == 1))
    FP_MU = np.sum((significant_edges == 1) & (ground_truth_vec == 0))
    FN_MU = np.sum((significant_edges == 0) & (ground_truth_vec == 1))
    TN_MU = np.sum((significant_edges == 0) & (ground_truth_vec == 0))

    return np.median(A_mat - B_mat, axis=0), TP_MU, FP_MU, FN_MU, TN_MU


def NBS_results(X_A_mat, X_B_mat, ground_truth, B, Th=3.1, cov_analysis=False):
    N, p, _ = X_A_mat.shape

    A_mat = np.zeros((p, p, N))
    B_mat = np.zeros((p, p, N))

    for i in range(N):
        if cov_analysis:
            A_mat[:, :, i] = np.cov(X_A_mat[i])
            B_mat[:, :, i] = np.cov(X_B_mat[i])
        else:
            A_mat[:, :, i] = np.corrcoef(X_A_mat[i])
            B_mat[:, :, i] = np.corrcoef(X_B_mat[i])

    # Fisher Z ONLY for correlation
    if not cov_analysis:
        A_mat = fisher_z_transform(A_mat)
        B_mat = fisher_z_transform(B_mat)

    # Threshold
    t_threshold = Th

    # Run NBS
    with suppress_output():
        pval, adj_matrix, null_distribution = bct.nbs_bct(
            A_mat, B_mat, t_threshold, B, paired=True
        )

    nbs_matrix = (adj_matrix > 0).astype(int)

    # Metrics
    TP = np.sum((nbs_matrix == 1) & (ground_truth == 1))
    FP = np.sum((nbs_matrix == 1) & (ground_truth == 0))
    FN = np.sum((nbs_matrix == 0) & (ground_truth == 1))
    TN = np.sum((nbs_matrix == 0) & (ground_truth == 0))

    return TP, FP, FN, TN, nbs_matrix


def our_results(X_A_mat, X_B_mat, ground_truth, B,l, k = "data", perm_type="AB", dcov = False):
    p = X_A_mat.shape[1]
    
    Dcorr_A = compute_distance_correlation(X_A_mat)
    Dcorr_B = compute_distance_correlation(X_B_mat)
    
    L_A = compute_laplacian(Dcorr_A)
    L_B = compute_laplacian(Dcorr_B)

    if k == "data":
        statistic_values = np.zeros(l)
        for j in range(l):
            statistic_values[j] = test_stat_values(L_A, L_B, j)[0]
        k = 2 + np.argmax(statistic_values[2:])
    
    elif isinstance(k, str):
        raise ValueError("Please enter a valid k type ('data' or int)")
        
    k_star = k        
    Q_A = compute_Q(L_A,k)
    Q_B = compute_Q(L_B,k)
 
    t_stat = (Q_B@L_A@Q_B - Q_A@L_B@Q_A)  #L_A - L_B
    d_t, v_t = compute_leading_eigenvectors_abs(t_stat, 5)
    v_t = np.abs(v_t)
    v_t = v_t/np.sum(v_t,axis=0)

    
    v_Ts = np.zeros((B,p,5))  
    L_Ts = np.zeros((B,p,p))  
    # Find a threshold (Permutation):
    
    for i in range(B):
        if perm_type == "4":
            perm_A_mat, perm_B_mat = permute_data_4(X_A_mat, X_B_mat)
        elif perm_type == "AB":
            perm_A_mat, perm_B_mat = permute_data(X_A_mat, X_B_mat)
        else:
            raise ValueError("Please enter a valid permutation type ('4' or 'AB')")
        
            
        corr_A = compute_distance_correlation(perm_A_mat)
        corr_B = compute_distance_correlation(perm_B_mat)
    
        # Laplacian over the permuted data
    
        L_A_p = compute_laplacian(corr_A)
        L_B_p = compute_laplacian(corr_B)

        if k == "data":
            statistic_values = np.zeros(l)
            for j in range(l):
                statistic_values[j] = test_stat_values(L_A_p, L_B_p, j)[0]
            k = 2 + np.argmax(statistic_values[2:])
        
        Q_A_p = compute_Q(L_A_p,k)
        Q_B_p = compute_Q(L_B_p,k)

        t_stat_p = (Q_B_p@L_A_p@Q_B_p - Q_A_p@L_B_p@Q_A_p) # L_A_p - L_B_p #
        L_Ts[i,:,:] = t_stat_p
        d_t_p, v_t_p = compute_leading_eigenvectors_abs(t_stat_p, 6)        
        v_t_p = np.abs(v_t_p)
        v_t_p = v_t_p/np.sum(v_t_p,axis=0)
        v_Ts[i,:,:] =  v_t_p[:,:5]    
    
    E_pvals = []

    for i in range(p):
        pv = np.mean(np.abs(v_Ts[:,i,0]) >= np.abs(v_t[i,0]))
        # p_AB = np.min((1-p_AB,p_AB))
        E_pvals.append(pv)
      

    fdr_res,_ = fdrcorrection(E_pvals, alpha=0.05, method='i')
    regions = np.where(fdr_res)[0]

    TP = len(set(regions) & set(ground_truth))
    FP = len(set(regions) - set(ground_truth))
    FN = len(set(ground_truth) - set(regions))

    all_nodes = set(range(p))
    detected_set = set(regions)
    gt_set = set(ground_truth)
    
    TN = len(all_nodes - (detected_set | gt_set))

    return v_t, TP, FP, FN, TN, L_Ts, v_Ts, t_stat, k_star,regions
    

# def PPI_results_neural(X_A_mat, X_B_mat, ground_truth, seed_index):
#     """
#     Neural-level PPI for simulated (non-BOLD) data.
#     X_A_mat, X_B_mat: (N, p, T)
#     ground_truth: (p,) binary labels
#     seed_index: int
#     """
#     X_All = np.concatenate((X_A_mat, X_B_mat), axis=2)

#     N = X_All.shape[0]
#     p = X_All.shape[1]
#     T = X_All.shape[2]

#     # Psychological regressor: +1 for condition A (first half), -1 for condition B (second half)
#     psych = np.ones(T)
#     psych[T//2:] = -1
#     psych = psych - np.mean(psych)

#     ppi_betas = np.zeros((N, p))

#     for subj in range(N):
#         BOLD_data = X_All[subj, :, :]  # (p, T)
#         seed = BOLD_data[seed_index, :]
#         seed = seed - np.mean(seed)

#         # Interaction term at neural level
#         ppi = (seed * psych)
#         ppi = ppi - np.mean(ppi)

#         # Design matrix
#         X = sm.add_constant(pd.DataFrame({
#             'psych': psych,
#             'seed': seed,
#             'ppi': ppi
#         }))

#         # Fit GLM for each region
#         glm_results = [sm.OLS(BOLD_data[r, :], X).fit() for r in range(p)]
#         ppi_betas[subj, :] = np.array([res.params['ppi'] for res in glm_results])

#     # Group-level stats
#     t_vals, p_vals = stats.ttest_1samp(ppi_betas, popmean=0, axis=0)
#     _, p_fdr_corrected, _, _ = multipletests(p_vals, alpha=0.05, method='fdr_bh')
#     significant_regions_ppi = np.where(p_fdr_corrected < 0.05)[0]

#     detected_regiones_ppi = np.array([1 if i in significant_regions_ppi else 0 for i in range(p)])

#     gt_bool = [1 if i in ground_truth else 0 for i in range(p)]
#     TP_ppi = np.sum(((detected_regiones_ppi) == 1) & (gt_bool == 1))
#     FP_ppi = np.sum((detected_regiones_ppi == 1) & (gt_bool == 0))
#     FN_ppi = np.sum((detected_regiones_ppi == 0) & (gt_bool == 1))
#     TN_ppi = np.sum((detected_regiones_ppi == 0) & (gt_bool == 0))

#     return np.mean(ppi_betas, axis=0), TP_ppi, FP_ppi, FN_ppi, TN_ppi


import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests


def PPI_results_neural(X_A_mat, X_B_mat, ground_truth, seed_index):
    """
    Neural-level PPI for simulated (non-BOLD) data.

    Parameters
    ----------
    X_A_mat, X_B_mat : ndarray
        Shape (N, p, T)

    ground_truth : list or array
        Indices of true changed regions.

    seed_index : int
        Seed region index.
    """

    # Concatenate conditions along time axis
    X_All = np.concatenate((X_A_mat, X_B_mat), axis=2)

    N = X_All.shape[0]
    p = X_All.shape[1]
    T = X_All.shape[2]

    # Psychological regressor
    psych = np.ones(T)
    psych[T // 2:] = -1

    # Z-score psych regressor
    psych = stats.zscore(psych)

    ppi_betas = np.zeros((N, p))

    for subj in range(N):

        BOLD_data = X_All[subj, :, :]  # (p, T)

        # Seed signal
        seed = BOLD_data[seed_index, :]

        # Z-score seed
        seed = stats.zscore(seed)

        # Interaction term
        ppi = seed * psych

        # Z-score interaction term
        ppi = stats.zscore(ppi)

        # Design matrix
        X = sm.add_constant(pd.DataFrame({
            'psych': psych,
            'seed': seed,
            'ppi': ppi}))

        for r in range(p):

            # Skip seed self-connection
            if r == seed_index:
                ppi_betas[subj, r] = 0
                continue

            # Response variable
            y = stats.zscore(BOLD_data[r, :])

            # Handle possible constant signals
            if np.any(np.isnan(y)):
                ppi_betas[subj, r] = 0
                continue

            # Fit GLM
            res = sm.OLS(y, X).fit()

            ppi_betas[subj, r] = res.params['ppi']

    # Group-level statistics
    t_vals, p_vals = stats.ttest_1samp(ppi_betas, popmean=0,axis=0)
    p_vals[seed_index] = 1.0

    # FDR correction
    _, p_fdr_corrected, _, _ = multipletests(p_vals, alpha=0.05,method='fdr_bh')

    significant_regions_ppi = np.where(p_fdr_corrected < 0.05)[0]

    detected_regions_ppi = np.array([1 if i in significant_regions_ppi else 0 for i in range(p) ])

    gt_bool = np.array([1 if i in ground_truth else 0 for i in range(p)])

    TP_ppi = np.sum((detected_regions_ppi == 1) & (gt_bool == 1))
    FP_ppi = np.sum((detected_regions_ppi == 1) & (gt_bool == 0))
    FN_ppi = np.sum((detected_regions_ppi == 0) & (gt_bool == 1))
    TN_ppi = np.sum((detected_regions_ppi == 0) & (gt_bool == 0))

    return (np.mean(ppi_betas, axis=0),TP_ppi,FP_ppi, FN_ppi,TN_ppi)

    
def compute_metrics(TP, FP, FN):
    precision = TP / (TP + FP + 1e-10)
    recall = TP / (TP + FN + 1e-10)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
    return precision, recall, f1


def Kernel_matrix(df, epsilon, sig = False):
    
    #euclidian distance matrix:
    D = squareform(pdist(df,'euclidean'))
    dist_sort = np.sort(D,axis = 1)
    if sig:
        K = np.exp(-(D**2)/sig)
    else:
        sigmas = dist_sort[:,round(epsilon)]
        Sig = np.outer(sigmas,sigmas)
        K = np.exp(-(D**2)/Sig)
    return K


def Kernel_matrix_D(D, epsilon, sig = False):
    
    #euclidian distance matrix:
    dist_sort = np.sort(D,axis = 1)
    if sig:
        K = np.exp(-(D**2)/sig)
    else:
        sigmas = dist_sort[:,round(epsilon)]
        Sig = np.outer(sigmas,sigmas)
        K = np.exp(-(D**2)/Sig)
    return K


def compute_Q(D,l):
    p = D.shape[0]
    lam,V = compute_leading_eigenvectors(D,l)
    Q = np.eye(p)-V@V.T
    return Q


def compute_laplacian(K):
    deg = np.diag(np.sum(K,axis = 1)**(-0.5))
    L = deg@K@deg
    return L

def test_stat_values(L_A, L_B, k):
    Q_A = compute_Q(L_A, k)
    Q_B = compute_Q(L_B, k)
    
    t_stat = Q_B@L_A@Q_B - Q_A@L_B@Q_A #L_A - L_B #
    d_t, v_t = compute_leading_eigenvectors_abs(t_stat, 10)
    v_t = np.abs(v_t)
    v_t = v_t/np.sum(v_t,axis=0)
    
    return np.linalg.norm(v_t[:,0]), np.max(v_t), np.sum(np.sort(v_t)[::-1][:20])

def compute_leading_eigenvectors(R,d):
    lam,V = np.linalg.eigh(R)
    sort_idx = np.argsort(lam)[::-1]
    lam = lam[sort_idx]
    V = V[:,sort_idx]        
    return lam[:d],V[:,:d]


def compute_leading_eigenvectors_opp(R,d):
    lam,V = np.linalg.eigh(R)
    sort_idx = np.argsort(lam)
    lam = lam[sort_idx]
    V = V[:,sort_idx]        
    return lam[:d],V[:,:d]


def compute_leading_eigenvectors_abs(R,d):
    lam,V = np.linalg.eigh(R)
    sort_idx = np.argsort(np.abs(lam))[::-1]
    lam = lam[sort_idx]
    V = V[:,sort_idx]        
    return lam[:d],V[:,:d]



def fisher_z_transform(corr_matrix):
    return 0.5 * np.log((1 + corr_matrix) / (1 - corr_matrix + 0.000001))


def fast_pairwise_distnace_correlation(X):
    # compute distance correlation between all rows of X
    p,T = X.shape
    D_t = np.zeros((T,T,p))
    for i in range(p):
        x = X[[i],:].T        
        #D_t[:,:,i] = squareform(pdist(x))
        D_t[:,:,i] = np.abs(x-x.T)
        D_t[:,:,i] = D_t[:,:,i]-np.mean(D_t[:,:,i],axis = 0,keepdims=True)-np.mean(D_t[:,:,i],axis = 1,keepdims=True)+np.mean(D_t[:,:,i])
    D_vec = np.reshape(D_t,(T**2,p),order='F').T
    rho = D_vec@D_vec.T
    rho_2 = np.sum(D_vec**2,axis = 1)
    rho_mat = np.sqrt(rho/np.sqrt(np.outer(rho_2,rho_2)))
    return rho_mat

# def compute_distance_correlation(X, dcov=False):
#     # X is tensor of dimensions n X R X T
#     # R is number of regions
#     # n is number of patients
#     # T is number of time points
    
#     n,R,T = X.shape
#     D_tensor = np.zeros((R,T,T))
#     H = np.eye(T)-np.ones((T,T))/T
    
#     # compute centered distance matrices
#     for r in range(R):
#         D_tensor[r,:,:] = H@squareform(pdist(X[:,r,:].T))@H
    
#     M = np.reshape(D_tensor,(R,T*T))
#     D = np.corrcoef(M)

#     # compute distance covariance matrix manually
#     Dcov = (M @ M.T) / (T*T)

#     if dcov:
#         return Dcov
#     else:
#         return np.sqrt(D)
    
def compute_distance_correlation(X):

    N, R, T = X.shape
    H = np.eye(T) - np.ones((T, T)) / T
    A = np.zeros((R, T, T))

    for r in range(R):
        Y = X[:, r, :].T 
        D = squareform(pdist(Y))
        A[r] = H @ D @ H

    M = A.reshape(R, -1)
    G = M @ M.T

    norms = np.sqrt(np.diag(G))

    dcorr = G / np.outer(norms, norms)

    return dcorr
    
    
def compute_one_sided_pvalues_upper(t_obs, mu_null, std_null):
    # Compute one-sided p-values (right tail) based on bootstrap-estimated null distributions.

    # Prevent division by zero
    std_null = np.where(std_null == 0, 1e-10, std_null)
    
    z_scores = (t_obs - mu_null) / std_null
    p_values = 1 - norm.cdf(z_scores)  # right-tail test (large values are significant)
    
    return p_values




def compute_snr(signal, observed):

    noise = np.abs(observed - signal)
    signal_power = np.var(signal)
    noise_power = np.var(noise)
    snr = signal_power / noise_power
    snr_db = 10 * np.log10(snr)
    return snr_db


def compute_two_sided_pvalues(t_obs, mu_null, std_null):   
    # Compute two-sided p-values based on bootstrap-estimated null distributions.

    # Prevent division by zero
    std_null = np.where(std_null == 0, 1e-10, std_null)
    
    z_scores = np.abs((t_obs - mu_null) / std_null)
    p_values = 2 * (1 - norm.cdf(z_scores))
    
    return p_values


def dfun(u, v):
    return dcor.distance_correlation(u,v)


def distance_corr(df):
    """ Function that calculates the distance correlation of a dataframe """
    
    n = df.shape[0] # number of entries on which the correlation is calculated 
    dcorr_mat = np.ones((n,n))
    
    # Loop over upper triangular
    for i in range(n):
        for j in range(i,n):
            d_c = dcor.distance_correlation(df[i,:],df[j,:])
            dcorr_mat[i,j] = d_c
            dcorr_mat[j,i] = d_c
    
    return dcorr_mat


def empirical_p_value(t_obs, t_null):
    # Two-sided empirical p-values
    p = np.mean(np.abs(t_null) >= np.abs(t_obs))
    p = np.min((1-p,p))
    return p
    

def estimate_local_fdr(z_scores, bandwidth=0.3, plot=True):
    z_scores = np.asarray(z_scores)
    
    # Fit empirical density f(z) using KDE
    kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth).fit(z_scores[:, None])
    log_dens = kde.score_samples(z_scores[:, None])
    f_z = np.exp(log_dens)
    
    # Fit empirical null f0(z) ~ N(mu, sigma)
    mu, std = np.mean(z_scores), np.std(z_scores)
    f0_z = norm.pdf(z_scores, loc=mu, scale=std)
    
    # Compute local fdr = f0(z) / f(z)
    lfdr = f0_z / f_z
    lfdr = np.clip(lfdr, 0, 1)  # bound between 0 and 1
    
    if plot:
        plt.hist(z_scores, bins=50, density=True, alpha=0.4, label="Empirical")
        z_grid = np.linspace(min(z_scores), max(z_scores), 200)
        plt.plot(z_grid, norm.pdf(z_grid, loc=mu, scale=std), label="Empirical Null", color="red")
        plt.legend()
        plt.title("Z-score Distribution and Empirical Null")
        plt.show()
    
    return lfdr, z_scores

def estimate_snr_via_smoothing(x, window_size=5):
    signal_estimate = uniform_filter1d(x, size=window_size)
    noise_estimate = x - signal_estimate
    power_signal = np.var(signal_estimate)
    power_noise = np.var(noise_estimate)
    snr = power_signal / power_noise
    snr_db = 10 * np.log10(snr)
    return snr_db
    

def extract_upper_triangle(matrix):
    n_regions = matrix.shape[1]  # Number of ROIs
    triu_indices = np.triu_indices(n_regions, k=1)  # Get upper triangle indices
    return matrix[:, triu_indices[0], triu_indices[1]]  # Extract upper triangle values




def gen_comb(alpha, b_size, s_list, T, N, gamma,q,q_b,n_group, freq_max,std_noise = 0.1 ):
    
    X_A_non, X_B_non = gen_non_linear_data(N, q, q_b, n_group, T, freq_max)
    X_A_lin, X_B_lin = gen_linear_data(b_size, s_list, T, N, gamma)

    X_A_mat = alpha*X_A_lin + (1-alpha)*X_A_non
    X_B_mat = alpha*X_B_lin + (1-alpha)*X_B_non

    return X_A_mat, X_B_mat
    
    

def gen_comb_data(N,q,q_b,n_group, T,alpha, freq_max, std_noise = 0.25):
    p= q*n_group
    
    X_A_mat = np.zeros((N,p,T))
    X_B_mat = np.zeros((N,p,T))
    
    for i in range(N):
        
        R_A = np.eye(q) 
        R_B = np.eye(q_b) 
        seeds_A = np.random.multivariate_normal(np.zeros(q), R_A,size = T).T


        Freq = [np.random.choice(np.arange(1,freq_max,1), size=1, replace=False) for i in range(n_group)]
        Fase = [np.random.choice([-(np.pi)/2,0, (np.pi)/2]) for i in range(n_group)]
        betas = np.random.choice(np.linspace(0.1,0.5,1000), size=n_group, replace=False ) 
        
        for j in range(0,n_group):
    
            x_lin = linear_features(seeds_A, np.array([betas[j]]*q))
            x_nonlin = non_linear_features(seeds_A, Freq[j], Fase[j])
            
            X_A_mat[i,(j*q):((j+1)*q),:] = alpha*x_lin + (1-alpha)*x_nonlin #+ np.random.normal(0, std_noise, size=(q, T))

        
        seeds_B = np.random.multivariate_normal(np.zeros(q_b), R_B,size = T).T
        
        
        for j in range(0,n_group//2):            
            x_lin = linear_features(seeds_B, np.array([betas[j]]*q_b))
            x_nonlin = non_linear_features(seeds_B,  Freq[j], Fase[j])
            
            X_B_mat[i,j*q_b:(j+1)*q_b,:] = alpha*x_lin + (1-alpha)*x_nonlin #+ np.random.normal(0, std_noise, size=(q_b, T))
        
        for j in range(n_group//2):            
            q_=q-1
            n_start = n_group//2*q_b
            
            x_lin = linear_features(seeds_B[:q_,:], np.array([betas[n_group//2+j]]*q_))
            x_nonlin = non_linear_features(seeds_B[:q_,:],  Freq[n_group//2+j], Fase[n_group//2+j])
            
            X_B_mat[i,(n_start+j*q_):(n_start+(j+1)*q_),:] = alpha*x_lin + (1-alpha)*x_nonlin #+ np.random.normal(0, std_noise, size=(q_, T))
           
          
        X_A_mat[i,:,:] += np.random.normal(loc=0.0, scale= std_noise, size=(p,T))   
        X_B_mat[i,:,:] += np.random.normal(loc=0.0, scale= std_noise, size=(p,T))   

    # Generate ground truth vector
    groups_b = np.tile(np.arange(q_b), 9)
    groups_b_ord = np.concatenate((groups_b,np.tile(np.arange(q_), 9)))
    
    groups_a_ord = np.tile(np.arange(q), 18)
    ord_a = np.argsort(groups_a_ord,kind='stable')
    ord_b = np.argsort(groups_b_ord,kind='stable')

    X_A_mat = X_A_mat[:,ord_a,:]
    X_B_mat = X_B_mat[:,ord_b,:]
    
    return X_A_mat, X_B_mat
    


def gen_null_non_linear_data(N,q,n_group, T,freq_max):
    p= q*n_group
    
    X_A_mat = np.zeros((N,p,T))
    X_B_mat = np.zeros((N,p,T))
    
    for i in range(N):
        
        R_A = np.eye(q) 
        R_B = np.eye(q) 
        X_A_mat[i,:q,:] = np.random.multivariate_normal(np.zeros(q), R_A,size = T).T
    
        for j in range(1,n_group):
            freq = np.random.choice(np.arange(1,freq_max,1), size=1, replace=False)
            fase = np.random.choice([-(np.pi)/2,0, (np.pi)/2])
            X_A_mat[i,(j*q):((j+1)*q),:] = np.sin(np.pi*int(freq)* X_A_mat[i,:q,:]+ fase)
    
        X_B_mat[i,:q,:] = np.random.multivariate_normal(np.zeros(q), R_B,size = T).T
    
        for j in range(1,n_group):
            freq = np.random.choice(np.arange(1,freq_max,1), size=1, replace=False)
            fase = np.random.choice([-(np.pi)/2,0, (np.pi)/2])
            X_B_mat[i,(j*q):((j+1)*q),:] = np.sin(np.pi*int(freq)* X_B_mat[i,:q,:]+ fase)
          
        X_A_mat[i,:,:] += np.random.normal(loc=0.0, scale= 0.1, size=(p,T))   
        X_B_mat[i,:,:] += np.random.normal(loc=0.0, scale= 0.1, size=(p,T))   

    # Generate ground truth vector
    groups_b_ord = np.tile(np.arange(q), 18)
    
    groups_a_ord = np.tile(np.arange(q), 18)
    ord_a = np.argsort(groups_a_ord,kind='stable')
    ord_b = np.argsort(groups_b_ord,kind='stable')

    X_A_mat = X_A_mat[:,ord_a,:]
    X_B_mat = X_B_mat[:,ord_b,:]

    return X_A_mat, X_B_mat



def l2(x):
    l2 = np.linalg.norm(x)
    return l2
    

def linear_features(x, betas):
    q, T = x.shape
    x_lin = betas[:, None] * x 
    
    return x_lin



def non_linear_features(x, freq, fase):
    q, T = x.shape
    x_nonlin = np.sin(np.pi*int(freq)* x+ fase) 
    
    return x_nonlin


def other_method(X_A_mat, X_B_mat,l=10, alpha=0.05):
    N,p,T = X_A_mat.shape

    v_A_, v_B_ = np.zeros((N,p)), np.zeros((N,p))
    
    for i in range(N):
        d = fast_pairwise_distnace_correlation(X_A_mat[i,:,:])
        La = compute_laplacian(d)
        lam_A,V_A = compute_leading_eigenvectors(La,p)
        
        d = fast_pairwise_distnace_correlation(X_B_mat[i,:,:])
        Lb = compute_laplacian(d)
        lam_B,V_B = compute_leading_eigenvectors(Lb,p)

        Q_A = compute_Q(La,l)
        Q_B = compute_Q(Lb,l)
    
        Fa = Q_B@La@Q_B 
        Fb = Q_A@Lb@Q_A

        da, v_a = compute_leading_eigenvectors_abs(Fa, 3)
        db, v_b = compute_leading_eigenvectors_abs(Fb, 3)

        v_a = np.abs(v_a[:,0])
        v_a = v_a/np.sum(v_a,axis=0)

        v_b = np.abs(v_b[:,0])
        v_b = v_b/np.sum(v_b,axis=0)
        
        v_A_[i,:] = v_a
        v_B_[i,:] = v_b
        
        
        
        
    # Perform paired t-test
    t_vals, p_vals = ttest_rel(v_A_ - np.median(v_A_), v_B_ - np.median(v_B_), axis=0)

    # Correct for multiple comparisons (False Discovery Rate)
    _, p_vals_corrected, _, _ = multipletests(p_vals, method='fdr_bh')

    # Threshold significant connections (p < 0.05)
    regions = p_vals_corrected < alpha

    
    return regions, v_A_, v_B_
    

def permutation_other(X_A_mat, X_B_mat, B,l):
    N = X_A_mat.shape[0]
    p = X_A_mat.shape[1]

    L_A_, L_B_ = np.zeros((N,p,p)), np.zeros((N,p,p))
    for i in range(N):
        d = fast_pairwise_distnace_correlation(X_A_mat[i,:,:])
        L_A_[i,:,:] = compute_laplacian(d)
        
        d = fast_pairwise_distnace_correlation(X_B_mat[i,:,:])
        L_B_[i,:,:] = compute_laplacian(d)
        
    
    L_A = np.mean(L_A_,axis=0)
    L_B = np.mean(L_B_,axis=0)

    Q_A = compute_Q(L_A,l)
    Q_B = compute_Q(L_B,l)
    
    t_stat = Q_B@L_A@Q_B - Q_A@L_B@Q_A
    d_t, v_t = compute_leading_eigenvectors_abs(t_stat, 5)
    v_t = np.abs(v_t)
    v_t = v_t/np.sum(v_t,axis=0)

    
    
    v_T4s = np.zeros((B,p,1))
    
    # Find a threshold (Permutation):
    
    for i in range(B):
        perm_A_mat, perm_B_mat = permute_data_4(X_A_mat, X_B_mat)
        
        L_A_p_, L_B_p_ = np.zeros((N,p,p)), np.zeros((N,p,p))
        for j in range(N):
            d = fast_pairwise_distnace_correlation(perm_A_mat[j,:,:])
            L_A_p_[j,:,:] = compute_laplacian(d)
            
            d = fast_pairwise_distnace_correlation(perm_B_mat[j,:,:])
            L_B_p_[j,:,:] = compute_laplacian(d)
            
        
        L_A_p = np.mean(L_A_p_,axis=0)
        L_B_p = np.mean(L_B_p_,axis=0)

        Q_A_p = compute_Q(L_A_p,l)
        Q_B_p = compute_Q(L_B_p,l)

        t_stat_p = Q_B_p@L_A_p@Q_B_p - Q_A_p@L_B_p@Q_A_p # L_A_p - L_B_p #
        d_t_p, v_t_p = compute_leading_eigenvectors_abs(t_stat_p, 3)  
        v_t_p = np.abs(v_t_p)
        v_t_p = v_t_p/np.sum(v_t_p,axis=0)

        v_T4s[i,:,0] =  v_t_p[:,0]
        
        

    E_pvals_4 = []
    
    
    for i in range(p):
        p_4 = np.mean(np.abs(v_T4s[:,i,0]) >= np.abs(v_t[i,0]))
        # p_4 = np.min((1-p_4,p_4))
        
        E_pvals_4.append(p_4)

    fdr_res4,_ = fdrcorrection(E_pvals_4, alpha=0.05, method='i')
    regions_4 = np.where(fdr_res4)[0]
    
    return regions_4, v_T4s, v_t
    

def permute_data_4(X_A_mat, X_B_mat):
    interval_size = X_A_mat.shape[2] // 4

    ## Permutations:
    perm_A = np.zeros(X_A_mat.shape)
    perm_B = np.zeros(X_A_mat.shape)

    for k in range(X_A_mat.shape[0]):
        
        signals = []
        for j in range(4):
            signals.append(X_A_mat[k,:,j*interval_size:(j+1)*interval_size])
            signals.append(X_B_mat[k,:,j*interval_size:(j+1)*interval_size])
        
        signals_order_A = np.random.choice(8, size=4, replace=False)
        signals_order_B = [i for i in range(8) if i not in signals_order_A]

        
        for j in range(4):   
            idx_A = signals_order_A[j]            
            idx_B = signals_order_B[j]
            perm_A[k,:,j*interval_size:(j+1)*interval_size] = signals[idx_A]
            perm_B[k,:,j*interval_size:(j+1)*interval_size] = signals[idx_B]
        
        
    return perm_A, perm_B


def permute_data(X_A_mat, X_B_mat):
    ## Generate random boolean mask for swapping
    swap_mask = np.random.rand(X_A_mat.shape[0]) < 0.5  

    # Use broadcasting to swap efficiently
    perm_A = np.where(swap_mask[:, None, None], X_B_mat, X_A_mat)
    perm_B = np.where(swap_mask[:, None, None], X_A_mat, X_B_mat)

    return perm_A, perm_B


    
def is_symmetric(A, tol=1e-8):
    return np.allclose(A, A.T, atol=tol)



def get_upper_idx(n):
    return np.triu_indices(n, k=1)  # exclude diagonal


def compute_pvals(L_true, L_perms):
    """
    L_true: (n, n)
    L_perms: (B, n, n)
    """
    n = L_true.shape[0]
    iu = get_upper_idx(n)
    
    true_vals = L_true[iu]              # (m,)
    perm_vals = L_perms[:, iu[0], iu[1]]  # (B, m)
    
    # two-sided permutation p-values
    B = L_perms.shape[0]
    pvals = np.mean(
        np.abs(perm_vals) >= np.abs(true_vals),
        axis=0
    )
    
    # optional: avoid zero p-values (recommended)
    pvals = (pvals * B + 1) / (B + 1)
    
    return pvals, iu

def fdr_correction(pvals, alpha=0.05):
    reject, pvals_corrected, _, _ = multipletests(
        pvals, alpha=alpha, method='fdr_bh'
    )
    return reject, pvals_corrected

def reconstruct_matrix(reject, iu, n):
    sig_matrix = np.zeros((n, n), dtype=int)
    sig_matrix[iu] = reject.astype(int)
    sig_matrix = sig_matrix + sig_matrix.T  # make symmetric
    return sig_matrix
    
