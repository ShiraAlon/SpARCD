import numpy as np
from simulation_functions import *

import pandas as pd

import scipy as sp

from scipy import stats





def gen_linear_data(b_size, s_list, T, N, gamma):

    R_A_list = [generate_block_psd_matrix(b_size[i],gamma) for i in range(3)]
    p = sum(b_size[0])
    X_A_mat = np.zeros((N,p,T))
    X_B_mat = np.zeros((N, p,T))

    for i in range(N):
        b_type = np.random.randint(0,2)
        R_A = R_A_list[b_type]
        R_B = np.copy(R_A)
        s = s_list[np.random.randint(0,2)]
        
        R_B[s:,sum(b_size[0][:-1]):s] = 0
        R_B[sum(b_size[0][:-1]):s,s:] = 0

        # Add some noise
        noise = np.random.normal(loc=0.0, scale= 0.01, size=(p,p))
        
        R_A = R_A + (noise@noise.T)
        R_B = R_B + (noise@noise.T)
            
        X_A_mat[i,:,:] = np.random.multivariate_normal(np.zeros(p),R_A,size = T).T
        X_B_mat[i,:,:] = np.random.multivariate_normal(np.zeros(p),R_B,size = T).T

    return X_A_mat, X_B_mat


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
            X_A_mat[i,(j*q):((j+1)*q),:] = np.sin(np.pi*int(Freq[j])* X_A_mat[i,:q,:]+ Fase[j])
    
        X_B_mat[i,:q_b,:] = np.random.multivariate_normal(np.zeros(q_b), R_B,size = T).T
        for j in range(1,n_group//2+1):
            X_B_mat[i,j*q_b:(j+1)*q_b,:] = np.sin(np.pi*int(Freq[j])* X_B_mat[i,:q_b,:] + Fase[j])
        
        for j in range(n_group//2):
            q_=q-1
            n_start = n_group//2*q_b
            X_B_mat[i,(n_start+j*q_):(n_start+(j+1)*q_),:] = np.sin(np.pi*int(Freq[n_group//2+j])* X_B_mat[i,:q_,:]+ Fase[n_group//2+j])
          
        X_A_mat[i,:,:] += np.random.normal(loc=0.0, scale= std_noise, size=(p,T))   
        X_B_mat[i,:,:] += np.random.normal(loc=0.0, scale= std_noise, size=(p,T))   

    # Generate ground truth vector
    groups_b = np.tile(np.arange(q_b), n_group//2)
    groups_b_ord = np.concatenate((groups_b,np.tile(np.arange(q_), n_group//2)))
    
    groups_a_ord = np.tile(np.arange(q), n_group)
    ord_a = np.argsort(groups_a_ord,kind='stable')
    ord_b = np.argsort(groups_b_ord,kind='stable')

    X_A_mat = X_A_mat[:,ord_a,:]
    X_B_mat = X_B_mat[:,ord_b,:]

    return X_A_mat, X_B_mat

def gen_comb(alpha, b_size, s_list, T, N, gamma,q,q_b,n_group, freq_max,std_noise = 0.1 ):
    
    X_A_non, X_B_non = gen_non_linear_data(N, q, q_b, n_group, T, freq_max)
    X_A_lin, X_B_lin = gen_linear_data(b_size, s_list, T, N, gamma)

    X_A_mat = alpha*X_A_lin + (1-alpha)*X_A_non
    X_B_mat = alpha*X_B_lin + (1-alpha)*X_B_non

    return X_A_mat, X_B_mat
    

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

