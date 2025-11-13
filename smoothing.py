
import numpy as np
from scipy.ndimage import median_filter

def median_smooth(x, k=5):
    return median_filter(x, size=(k,1))

def viterbi_decode(prob, trans):
    T, N = prob.shape
    dp = np.zeros((T, N))
    back = np.zeros((T, N), dtype=int)

    dp[0] = prob[0]

    for t in range(1, T):
        for j in range(N):
            scores = dp[t-1] + np.log(trans[:, j])
            best = np.argmax(scores)
            dp[t, j] = scores[best] + np.log(prob[t, j])
            back[t, j] = best

    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(dp[-1])
    for t in range(T-2, -1, -1):
        path[t] = back[t+1, path[t+1]]

    return path
