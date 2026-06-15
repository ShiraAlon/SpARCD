import numpy as np
from simulation_functions import *

import pandas as pd

import scipy as sp

from scipy import stats



def gen_non_linear_data(N,q,q_b,n_group, T,freq_max,std_noise = 0.1 ):
    p= q*n_group
    
    X_A_mat = np.zeros((N,p,T))
    X_B_mat = np.zeros((N,p,T))
    
    for i in range(N):
        
        R_A = np.eye(q) 
        R_B = np.eye(q_b) 
        X_A_mat[i,:q,:] = np.random.multivariate_normal(np.zeros(q), R_A,size = T).T

        Freq = [np.random.choice(np.arange(1,freq_max,1), size=1, replace=False)[0] for i in range(n_group)]
        Fase = [np.random.choice([-(np.pi)/2,0, (np.pi)/2]) for i in range(n_group)]
        
        for j in range(1,n_group):
            X_A_mat[i,(j*q):((j+1)*q),:] = np.sin(np.pi*int(Freq[j])* X_A_mat[i,:q,:]+ Fase[j]) + np.random.normal(0, std_noise, size=(q, T))
    
        X_B_mat[i,:q_b,:] = np.random.multivariate_normal(np.zeros(q_b), R_B,size = T).T
        for j in range(1,n_group//2+1):
            X_B_mat[i,j*q_b:(j+1)*q_b,:] = np.sin(np.pi*int(Freq[j])* X_B_mat[i,:q_b,:] + Fase[j])+ np.random.normal(0, std_noise, size=(q+1, T))
        
        for j in range(n_group//2):
            q_=q-1
            n_start = n_group//2*q_b
            X_B_mat[i,(n_start+j*q_):(n_start+(j+1)*q_),:] = np.sin(np.pi*int(Freq[n_group//2+j])* X_B_mat[i,:q_,:]+ Fase[n_group//2+j])+ np.random.normal(0, std_noise, size=(q_, T))
          
        # X_A_mat[i,:,:] += np.random.normal(loc=0.0, scale= std_noise, size=(p,T))   
        # X_B_mat[i,:,:] += np.random.normal(loc=0.0, scale= std_noise, size=(p,T))   

    # Generate ground truth vector
    groups_b = np.tile(np.arange(q_b), 9)
    groups_b_ord = np.concatenate((groups_b,np.tile(np.arange(q_), 9)))
    
    groups_a_ord = np.tile(np.arange(q), 18)
    ord_a = np.argsort(groups_a_ord,kind='stable')
    ord_b = np.argsort(groups_b_ord,kind='stable')

    X_A_mat = X_A_mat[:,ord_a,:]
    X_B_mat = X_B_mat[:,ord_b,:]

    return X_A_mat, X_B_mat
    


def permutation_compare(X_A_mat, X_B_mat, B,l):
    p = X_A_mat.shape[1]

    Dcorr_A = compute_distance_correlation(X_A_mat)
    Dcorr_B = compute_distance_correlation(X_B_mat)
    
    L_A = compute_laplacian(Dcorr_A)
    L_B = compute_laplacian(Dcorr_B)
    
    Q_A = compute_Q(L_A,l)
    Q_B = compute_Q(L_B,l)
    
    t_stat = Q_B@L_A@Q_B - Q_A@L_B@Q_A
    d_t, v_t = compute_leading_eigenvectors_abs(t_stat, 5)
    v_t = np.abs(v_t)
    v_t = v_t/np.sum(v_t,axis=0)

    
    
    v_Ts = np.zeros((B,p,1))
    v_T4s = np.zeros((B,p,1))

    
    # Find a threshold (Permutation):
    
    for i in range(B):
        perm_A_mat, perm_B_mat = permute_data()

        corr_A = compute_distance_correlation(perm_A_mat)
        corr_B = compute_distance_correlation(perm_B_mat)
    
        # Laplacian over the permuted data
    
        L_A_p = compute_laplacian(corr_A)
        L_B_p = compute_laplacian(corr_B)
        
        Q_A_p = compute_Q(L_A_p,l)
        Q_B_p = compute_Q(L_B_p,l)

        t_stat_p =  Q_B_p@L_A_p@Q_B_p - Q_A_p@L_B_p@Q_A_p #L_A_p - L_B_p #
        d_t_p, v_t_p = compute_leading_eigenvectors_abs(t_stat_p, 3)        
        v_t_p = np.abs(v_t_p)
        v_t_p = v_t_p/np.sum(v_t_p,axis=0)
        v_Ts[i,:,0] =  v_t_p[:,0]

        perm_A_mat, perm_B_mat = permute_data_4()
         
        corr_A = compute_distance_correlation(perm_A_mat)
        corr_B = compute_distance_correlation(perm_B_mat)
    
        # Laplacian over the permuted data
    
        L_A_p = compute_laplacian(corr_A)
        L_B_p = compute_laplacian(corr_B)
        
        Q_A_p = compute_Q(L_A_p,l)
        Q_B_p = compute_Q(L_B_p,l)

        t_stat_p = Q_B_p@L_A_p@Q_B_p - Q_A_p@L_B_p@Q_A_p #L_A_p - L_B_p # 
        d_t_p, v_t_p = compute_leading_eigenvectors_abs(t_stat_p, 3)  
        v_t_p = np.abs(v_t_p)
        v_t_p = v_t_p/np.sum(v_t_p, axis=0)

        v_T4s[i,:,0] =  v_t_p[:,0]
  

    E_pvals_AB = []
    E_pvals_4 = []
    
    
    for i in range(p):
        p_AB = np.mean(np.abs(v_Ts[:,i,0]) >= np.abs(v_t[i,0]))
        # p_AB = np.min((1-p_AB,p_AB))
        E_pvals_AB.append(p_AB)

        p_4 = np.mean(np.abs(v_T4s[:,i,0]) >= np.abs(v_t[i,0]))
        # p_4 = np.min((1-p_4,p_4))
        
        E_pvals_4.append(p_4)
        

    fdr_resAB,_ = fdrcorrection(E_pvals_AB, alpha=0.05, method='n')
    regions_AB = np.where(fdr_resAB)[0]

    fdr_res4,_ = fdrcorrection(E_pvals_4, alpha=0.05, method='n')
    regions_4 = np.where(fdr_res4)[0]
    
    return regions_AB, regions_4, v_Ts, v_T4s, v_t
    

