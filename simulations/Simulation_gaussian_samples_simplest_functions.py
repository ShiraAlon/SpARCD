import numpy as np
from simulation_functions import *
from statsmodels.stats.multitest import fdrcorrection
import pandas as pd
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

import scipy as sp

from scipy import stats

def compute_random_psd_matrix(l,gamma):
    A = np.random.randn(l,l)
    A = A@A.T
    lam,V = np.linalg.eigh(A)
    R = V@np.diag((1/np.arange(1,l+1))**gamma)@V.T
    return R


def generate_block_psd_matrix(b_size,gamma):
    p = np.sum(b_size)
    R = np.zeros((p,p))
    b_idx = np.hstack((0,np.cumsum(b_size)))
    for i in range(len(b_size)):                
        R[b_idx[i]:b_idx[i+1],b_idx[i]:b_idx[i+1]] = compute_random_psd_matrix(b_size[i],gamma)
    return R



def gen_linear_data(b_size, s_list, T, N, gamma):
    p = int(np.sum(b_size[0]))

    R_A_list = [generate_block_psd_matrix(b_size[i],gamma) for i in range(3)]

    X_A_mat = np.zeros((N,p,T))
    X_B_mat = np.zeros((N, p,T))

    for i in range(N):
        b_type = np.random.randint(0,2)
        R_A = R_A_list[b_type]
        end = b_size[b_type][0]
        R_B = np.copy(R_A)
        s = s_list[np.random.randint(0,2)]
        
        R_B[s:end,:s] = 0
        R_B[:s,s:end] = 0
        
        
        # Add some noise
        noise = np.random.normal(loc=0.0, scale= 0.01, size=(p,p))
        
        R_A = R_A + (noise@noise.T)
        R_B = R_B + (noise@noise.T)
            
        X_A_mat[i,:,:] = np.random.multivariate_normal(np.zeros(p),R_A,size = T).T
        X_B_mat[i,:,:] = np.random.multivariate_normal(np.zeros(p),R_B,size = T).T

    return X_A_mat, X_B_mat



def permutation_compare(X_A_mat, X_B_mat, B,l):
    p = X_A_mat.shape[1]

    Dcorr_A = compute_distance_correlation(X_A_mat)
    Dcorr_B = compute_distance_correlation(X_B_mat)
    
    L_A = compute_laplacian(Dcorr_A)
    L_B = compute_laplacian(Dcorr_B)

    #choose k:
    statistic_values = np.zeros((l,1))
    for j in range(l):
        statistic_values[j,:] = test_stat_values(L_A, L_B, j)[0]
    k = 2+ np.argmax(statistic_values[2:])
    
    
    Q_A = compute_Q(L_A,k)
    Q_B = compute_Q(L_B,k)
    
    t_stat = np.abs(Q_B@L_A@Q_B - Q_A@L_B@Q_A)
    d_t, v_t = compute_leading_eigenvectors(t_stat, 5)
    v_t = np.abs(v_t)
    v_t = v_t/np.sum(v_t,axis=0)

    
    v_Ts = np.zeros((B,p,1))
    v_T4s = np.zeros((B,p,1))
    
    # Find a threshold (Permutation):
    
    for i in range(B):
        perm_A_mat, perm_B_mat = permute_data(X_A_mat, X_B_mat)
         
        corr_A = compute_distance_correlation(perm_A_mat)
        corr_B = compute_distance_correlation(perm_B_mat)
    
        # Laplacian over the permuted data
    
        L_A_p = compute_laplacian(corr_A)
        L_B_p = compute_laplacian(corr_B)
        
        #choose k:
        statistic_values = np.zeros((l,1))
        for j in range(l):
            statistic_values[j,:] = test_stat_values(L_A_p, L_B_p, j)[0]
        k = 2+ np.argmax(statistic_values[2:])
        
        Q_A_p = compute_Q(L_A_p,k)
        Q_B_p = compute_Q(L_B_p,k)

        t_stat_p = np.abs(Q_B_p@L_A_p@Q_B_p - Q_A_p@L_B_p@Q_A_p) #L_A_p - L_B_p #
        d_t_p, v_t_p = compute_leading_eigenvectors(t_stat_p, 3)        
        v_t_p = np.abs(v_t_p)
        v_t_p = v_t_p/np.sum(v_t_p, axis=0)
        v_Ts[i,:,0] =  v_t_p[:,0]

        perm_A_mat, perm_B_mat = permute_data_4(X_A_mat, X_B_mat)
         
        corr_A = compute_distance_correlation(perm_A_mat)
        corr_B = compute_distance_correlation(perm_B_mat)
    
        # Laplacian over the permuted data
    
        L_A_p = compute_laplacian(corr_A)
        L_B_p = compute_laplacian(corr_B)

        #choose k:
        statistic_values = np.zeros((l,1))
        for j in range(l):
            statistic_values[j,:] = test_stat_values(L_A_p, L_B_p, j)[0]
        k = 2+ np.argmax(statistic_values[2:])
        
        Q_A_p = compute_Q(L_A_p,k)
        Q_B_p = compute_Q(L_B_p,k)

        t_stat_p = np.abs(Q_B_p@L_A_p@Q_B_p - Q_A_p@L_B_p@Q_A_p) # L_A_p - L_B_p #
        d_t_p, v_t_p = compute_leading_eigenvectors(t_stat_p, 3)  
        v_t_p = np.abs(v_t_p)
        v_t_p = v_t_p/np.sum(v_t_p,axis=0)

        v_T4s[i,:,0] =  v_t_p[:,0]
        
        
        # if i%100==0:
        #     print(i)

    E_pvals_AB = []
    E_pvals_4 = []
    
    
    for i in range(p):
        p_AB = np.mean(np.abs(v_Ts[:,i,0]) >= np.abs(v_t[i,0]))
        # p_AB = np.min((1-p_AB,p_AB))
        E_pvals_AB.append(p_AB)

        p_4 = np.mean(np.abs(v_T4s[:,i,0]) >= np.abs(v_t[i,0]))
        # p_4 = np.min((1-p_4,p_4))
        E_pvals_4.append(p_4)
        

    fdr_resAB,_ = fdrcorrection(E_pvals_AB, alpha=0.05, method='i')
    regions_AB = np.where(fdr_resAB)[0]

    fdr_res4,_ = fdrcorrection(E_pvals_4, alpha=0.05, method='i')
    regions_4 = np.where(fdr_res4)[0]
    
    return regions_AB, regions_4,v_Ts, v_T4s, v_t #  
    
