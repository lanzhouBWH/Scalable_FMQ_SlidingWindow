import cvxpy as cp
import numpy as np
from joblib import Parallel, delayed


def defined_algorithm(MW_results,QR_results,taus):
    window_size=MW_results[0][1].shape[0]
    P=MW_results[0][1].shape[1]
    windows = [taus[point: point + window_size] 
           for point in range(0, len(taus) - window_size + 1)]
    stacked = np.vstack(windows)
    final=QR_results*0
    
    for tt in range(1,len(taus)-1):
        for pp in range(1,P):
            location=list(zip(*np.where(stacked == taus[tt])))
            filtered = [pair for pair in location if pair[1] not in (0, window_size - 1)]
            expanded = [(i, j + delta) for i, j in filtered if j != 0 for delta in (-1, 1)]
            values = [MW_results[expanded[ii][0]][1][expanded[ii][1], pp]
            for ii in range(len(expanded))]
            values_mat = np.array(values).reshape(-1, 2)
            r,c=values_mat.shape
            vv_ori=np.kron(np.ones((r, 1)),[QR_results[tt-1,pp],QR_results[tt+1,pp]])
            diff=values_mat-vv_ori
            # mean of each row
            row_mean = diff.mean(axis=1)
            # sum of absolute values of each row
            row_abs_sum = np.abs(diff).mean(axis=1)
            # ratio
            result = row_mean / row_abs_sum
            QQ=np.mean((result+1)/2)
            VV=np.arange(1, len(location) + 1)-1
            position=np.quantile(VV, QQ,method="nearest")
            myvalue = MW_results[location[position][0]][1][location[position][1], pp]
            final[tt,pp]=myvalue
    
    for tt in [0,len(taus)-1]:
        for pp in range(1,P):
            if tt==0:
                final[tt,pp]=MW_results[0][1][0, pp]
            elif tt==len(taus)-1:
                final[tt,pp]=MW_results[len(taus)-window_size-1][1][window_size-1, pp]
    return final
