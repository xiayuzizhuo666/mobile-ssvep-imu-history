"""Stable implementation of the 16-tap, six-reference RLS baseline."""
import math

import numpy as np
from scipy import linalg


def tap_basis():
    # z = xT, where z contains scaled backward differences at the current sample.
    # T is invertible and upper triangular. The original penalty becomes ||T b||².
    t = np.zeros((16,16))
    for k in range(16):
        for lag in range(k+1):
            t[lag,k] = (-1)**lag * math.comb(k,lag) * 2**k
    return np.kron(t,np.eye(6))


def lag_differences(padded,start,stop):
    # Form differences by recursive subtraction to avoid cancellation in x @ T.
    segment = padded[start:stop+15]
    columns = [segment[15:]]
    for order in range(1,16):
        segment = np.diff(segment,axis=0)
        columns.append(segment[15-order:] * 2**order)
    return np.column_stack(columns)


def rls_residual(eeg, imu):
    """Square-root information RLS with the pilot's exact prior and forgetting.

    Within a block, the Cholesky innovations of the prior predictive covariance
    recover the one-step residual at each sample. Lower triangular prediction
    uses only earlier responses. QR folds the observations into the next prior.
    """
    taps, decay, block_size = 16, .999, 96
    size = taps * imu.shape[1]
    padded = np.pad(imu, ((taps-1,0),(0,0)))
    factor = np.zeros((size,size+eeg.shape[1]))
    factor[:,:size] = .1*tap_basis()
    residual = np.empty_like(eeg)
    for start in range(0,len(eeg),block_size):
        stop = min(start+block_size,len(eeg))
        count = stop-start
        x = lag_differences(padded,start,stop)
        root_prior = factor * decay**(count/2)
        weights = decay**(np.arange(count-1,-1,-1)/2)
        wx = x * weights[:,None]
        wy = eeg[start:stop] * weights[:,None]
        u = linalg.solve_triangular(root_prior[:,:size].T,wx.T,lower=True).T
        innovations = linalg.cholesky(np.eye(count)+u@u.T,lower=True)
        observed = wy-u@root_prior[:,size:]
        white = linalg.solve_triangular(innovations,observed,lower=True)
        residual[start:stop] = white * (np.diag(innovations)/weights)[:,None]
        stack = np.vstack((root_prior,np.column_stack((wx,wy))))
        factor = linalg.qr(stack,mode="r")[0][:size]
    assert np.isfinite(residual).all()
    return residual


