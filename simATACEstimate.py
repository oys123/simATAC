import numpy as np
from scipy.stats import norm
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from typing import Union, Optional
from scipy.sparse import issparse, csr_matrix
from anndata import AnnData
from .simATACCountClass import simATACCount
from .utils import setParameters, simATACget, newsimATACCount,getCountFromSCE

def simATACEstimate(count: Union[csr_matrix, AnnData], 
                   object: Optional[simATACCount] = None, 
                   verbose: bool = True) -> simATACCount:
    """Estimate parameters for simATAC simulation from a real count matrix.
    
    Args:
        count: Sparse bin by cell count matrix or AnnData object
        object: simATACCount object to store estimated parameters
        verbose: Print progress messages if True
        
    Returns:
        simATACCount object with estimated parameters
        
    Example:
        >>> count = getCountFromh5("GSE99172.snap")
        >>> obj = simATACEstimate(count=count)
    """
    if object is None:
        object = newsimATACCount()
    
    if isinstance(count, csr_matrix):
        return _simATACEstimate_dgCMatrix(count, object, verbose)
    elif isinstance(count, AnnData):
        # 使用统一的getCountFromSCE函数提取计数矩阵
        count_matrix = getCountFromSCE(count)
        return _simATACEstimate_dgCMatrix(count_matrix, object, verbose)
    else:
        raise TypeError("Input must be sparse matrix or AnnData")


def _simATACEstimate_dgCMatrix(count: csr_matrix, 
                             object: simATACCount, 
                             verbose: bool) -> simATACCount:
    """Estimate parameters from sparse matrix input"""
    if not isinstance(object, simATACCount):
        raise TypeError("object must be of type simATACCount")
    
    # Set number of bins
    object = setParameters(object, nBins=count.shape[1])
    
    # Filter out cells with zero counts
    row_sums = count.sum(axis=1).A1
    count = count[row_sums != 0, :]
    
    # Normalize by library size
    lib_size = count.sum(axis=1).A1
    lib_med = np.median(lib_size)
    norm_factors = (lib_med / lib_size).reshape(-1, 1)
    norm_count = count.multiply(norm_factors)
    
    if count.shape[1] > 0:
        object = setParameters(object, default=False)
    
    if verbose: print("simATAC is:")
    
    if verbose: print("...estimating library size...")
    object = simATACEstLibSize(count, object)
    
    if verbose: print("...estimating non-zero cell proportion...")
    object = simATACEstNonZeroPro(norm_count, object)
    
    if verbose: print("...estimating bin mean...")
    object = simATACEstBinMean(norm_count, object)
    
    return object

def simATACEstLibSize(count: csr_matrix, object: simATACCount) -> simATACCount:
    """Estimate library size parameters using Gaussian mixture model"""
    lib_size = count.sum(axis=1).A1
    lib_size = lib_size[lib_size > 0]
    lib_size = np.log2(lib_size + 1)
    
    # Fit 2-component Gaussian mixture model
    gmm = GaussianMixture(n_components=2, max_iter=100)
    gmm.fit(lib_size.reshape(-1, 1))
    
    # Get parameters (sorted by means)
    order = np.argsort(gmm.means_.ravel())
    lib_mean1 = gmm.means_[order[0]][0]
    lib_mean2 = gmm.means_[order[1]][0]
    lib_sd1 = np.sqrt(gmm.covariances_[order[0]][0][0])
    lib_sd2 = np.sqrt(gmm.covariances_[order[1]][0][0])
    lib_prob = gmm.weights_[order[0]]
    
    return setParameters(object,
                        lib_mean1=lib_mean1,
                        lib_sd1=lib_sd1,
                        lib_mean2=lib_mean2,
                        lib_sd2=lib_sd2,
                        lib_prob=lib_prob)

def simATACEstNonZeroPro(count: csr_matrix, object: simATACCount) -> simATACCount:
    """Estimate non-zero cell proportions for each bin"""
    non_zero = (count != 0).sum(axis=0).A1
    non_zero_pro = non_zero / count.shape[0]
    
    return setParameters(object, non_zero_pro=non_zero_pro)

def simATACEstBinMean(count: csr_matrix, object: simATACCount) -> simATACCount:
    """Estimate polynomial relationship between bin means and non-zero proportions"""
    non_zero_pro = simATACget(object, "non_zero_pro")
    bin_mean = count.sum(axis=0).A1 / count.shape[0]
    
    # Filter out bins with high non-zero proportion(需设置)
    mask = non_zero_pro < 0.8
    X = non_zero_pro[mask].reshape(-1, 1)
    y = bin_mean[mask]
    
    # Fit quadratic polynomial
    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X)
    model = LinearRegression().fit(X_poly, y)
    
    c0 = model.intercept_
    c1 = model.coef_[1]
    c2 = model.coef_[2]
    
    return setParameters(object,
                       mean_coef0=c0,
                       mean_coef1=c1,
                       mean_coef2=c2)