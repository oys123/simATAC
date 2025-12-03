import numpy as np
import scipy.sparse as sp
import pandas as pd
from typing import Optional, Dict, Any
from anndata import AnnData
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from .simATACCountClass import simATACCount
from .utils import setParameters, simATACget, newsimATACCount, checkValidity


def simATACSimulate(object: Optional[simATACCount] = None,
                   verbose: bool = True,
                   **kwargs) -> AnnData:
    """Simulate bin by cell count matrix using simATAC methods.
    
    Args:
        object: simATACCount object with simulation parameters
        verbose: Print progress messages if True
        **kwargs: Additional parameters to override
        
    Returns:
        AnnData object containing simulated counts and metadata
    """
    if object is None:
        object = newsimATACCount()
    
    if not isinstance(object, simATACCount):
        raise TypeError("object must be of type simATACCount")
    
    if verbose: print("simATAC is:")
    if verbose: print("...updating parameters...")
    object = setParameters(object, **kwargs)
    
    # Validate parameters
    valid = checkValidity(object)
    if valid is not True:
        raise ValueError(f"Invalid parameters: {valid}")
    
    default = simATACget(object, "default")
    if default:
        if verbose: print("...setting default parameters...")
        object = setDefaultParameters(object)
    
    # Set random seed
    seed = simATACget(object, "seed")
    np.random.seed(seed)
    
    nCells = simATACget(object, "nCells")
    nBins = simATACget(object, "nBins")
    print(f"Simulating {nCells} cells and {nBins} bins...")
    
    if verbose: print("...setting up AnnData object...")
    cell_names = [f"Cell{i}" for i in range(1, nCells+1)]
    bin_names = getBinNames(object)
    
    # Create empty AnnData object
    adata = AnnData(
        X=sp.csr_matrix((nCells, nBins), dtype=np.float32),
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame(index=bin_names),
        uns={'Params': object}
    )
    
    # 1. Simulate library sizes
    if verbose: print("...simulating library size...")
    adata = simATACSimLibSize(object, adata)
    
    # 2. Simulate non-zero entries
    if verbose: print("...simulating non-zero cell proportion...")
    object = simATACSimZeroEntry(object)
    
    # 3. Simulate bin means
    if verbose: print("...simulating bin mean...")
    adata = simATACSimBinMean(object, adata)
    
    # 4. Generate final counts
    if verbose: print("...generating final counts...")
    adata = simATACSimTrueCount(object, adata)
    
    if verbose: print("...Done...")
    print("obj:",object)
    
    return adata

def setDefaultParameters(object: simATACCount) -> simATACCount:
    """Set default parameters using precomputed GSE99172 dataset coefficients"""
    # 这里需要替换为实际的数据文件路径
    data_path = "./simATAC-Python/inst/extdata/GSE99172.txt"
    try:
        data = pd.read_csv(data_path, header=None)
        data.columns = ["bin.mean", "non.zero.pro"]

        # Filter and fit polynomial
        mask = data["non.zero.pro"] < 0.8
        X = data.loc[mask, "non.zero.pro"].values.reshape(-1, 1)
        y = data.loc[mask, "bin.mean"].values
        
        # Fit quadratic polynomial
        poly = PolynomialFeatures(degree=2)
        X_poly = poly.fit_transform(X)
        model = LinearRegression().fit(X_poly, y)
        
        c0 = model.intercept_
        c1 = model.coef_[1]
        c2 = model.coef_[2]

        '''
        # R语言系数
        r_c0 = 0.002822035
        r_c1 = 0.6218985
        r_c2 = 1.976122

        # 绘制拟合效果图
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12, 7))
        
        # 原始数据点
        plt.scatter(X, y, color='blue', label='原始数据', alpha=0.5)
        
        # 生成拟合曲线
        x_fit = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
        x_fit_poly = poly.transform(x_fit)
        
        # Python拟合曲线
        y_fit_py = model.predict(x_fit_poly)
        plt.plot(x_fit, y_fit_py, color='red', 
                label=f'Python拟合: {c0:.6f} + {c1:.6f}x + {c2:.6f}x²')
        
        # R拟合曲线
        y_fit_r = r_c0 + r_c1*x_fit + r_c2*(x_fit**2)
        plt.plot(x_fit, y_fit_r, color='green', linestyle='--',
                label=f'R拟合: {r_c0:.6f} + {r_c1:.6f}x + {r_c2:.6f}x²')
        
        plt.xlabel('Non-zero Proportion')
        plt.ylabel('Bin Mean')
        plt.title('Python与R多项式回归拟合对比')
        plt.legend()
        plt.grid(True)
        plt.show()
        '''
        
        return setParameters(object,
                           non_zero_pro=data["non.zero.pro"].values,
                           mean_coef0=c0,
                           mean_coef1=c1,
                           mean_coef2=c2)
    except FileNotFoundError:
        raise FileNotFoundError("Default parameter file not found at {}".format(data_path))

def getBinNames(object: simATACCount) -> list:
    """Generate genomic bin names based on species information"""
    species = simATACget(object, "species")
    nBins = simATACget(object, "nBins")
    bin_coordinate_file = simATACget(object, "bin_coordinate_file")
    supported_ref = ['hg19', 'hg38', 'mm9', 'mm10']
    
    # 如果物种不支持且未提供坐标文件，则生成通用bin名称（Bin1, Bin2,...）
    if species not in supported_ref and bin_coordinate_file == 'None':
        print(f"{species} reference is not supported. Using generic bin names.")
        return [f"Bin{i}" for i in range(1, nBins+1)]
    
    # 如果提供了坐标文件，尝试读取文件并生成格式为"chr:start-end"的bin名称
    if bin_coordinate_file != 'None':
        try:
            data = pd.read_csv(bin_coordinate_file, sep='\t', header=0)
            return [f"{row['chr'].lower()}:{row['start']}-{row['end']}" 
                    for _, row in data.iterrows()]
        except FileNotFoundError:
            print("Coordinate file not found. Using generic bin names.")
    
    # 如果物种支持但未提供坐标文件，尝试从默认路径读取参考基因组坐标文件
    elif species in supported_ref:
        try:
            ref_file = f"./simATAC-Python/inst/extdata/{species}_genome_coordinates.txt"
            #data = pd.read_csv(ref_file, sep='\t', header=0)
            data = pd.read_csv(
                ref_file,
                sep='\s+',  # 匹配任意空白分隔符
                header=0,
                names=['chr', 'start', 'end'],  # 显式指定列名
                dtype={'chr': str, 'start': int, 'end': int}
            )
            return [f"{row['chr'].lower()}:{row['start']}-{row['end']}" 
                    for _, row in data.iterrows()]
        except FileNotFoundError:
            print("Reference file not found. Using generic bin names.")
    
    return [f"Bin{i}" for i in range(1, nBins+1)]

def simATACSimLibSize(object: simATACCount, adata: AnnData) -> AnnData:
    """Simulate library sizes using bimodal Gaussian mixture model"""
    nCells = simATACget(object, "nCells")
    lib_mean1 = simATACget(object, "lib_mean1")
    lib_mean2 = simATACget(object, "lib_mean2")
    lib_sd1 = simATACget(object, "lib_sd1")
    lib_sd2 = simATACget(object, "lib_sd2")
    lib_prob = simATACget(object, "lib_prob")
    
    # Sample components
    components = np.random.choice([0, 1], size=nCells, p=[lib_prob, 1-lib_prob])
    mus = np.array([lib_mean1, lib_mean2])
    sds = np.array([lib_sd1, lib_sd2])
    
    # Generate library sizes
    lib_size = np.random.normal(loc=mus[components], scale=sds[components])
    lib_size = np.power(2, lib_size) - 1
    
    # Store in AnnData
    adata.obs["LibSize"] = lib_size
    return adata

def simATACSimZeroEntry(object: simATACCount) -> simATACCount:
    """Simulate non-zero entries using binomial distribution"""
    nCells = simATACget(object, "nCells")
    nBins = simATACget(object, "nBins")
    non_zero_pro = simATACget(object, "non_zero_pro")
    
    # Simulate using binomial distribution
    new_non_zero = np.random.binomial(nCells, non_zero_pro) / nCells
    return setParameters(object, non_zero_pro=new_non_zero)

def simBinMeans(p: float, c0: float, c1: float, c2: float) -> float:
    """Helper function to calculate bin means from polynomial"""
    return c0 + c1*p + c2*p*p

def simATACSimBinMean(object: simATACCount, adata: AnnData) -> AnnData:
    """Simulate bin means using polynomial coefficients"""
    non_zero_pro = simATACget(object, "non_zero_pro")
    c0 = simATACget(object, "mean_coef0")
    c1 = simATACget(object, "mean_coef1")
    c2 = simATACget(object, "mean_coef2")
    
    # Calculate bin means
    bin_means = np.array([simBinMeans(p, c0, c1, c2) for p in non_zero_pro])
    adata.var["BinMean"] = bin_means
    return adata

def simATACSimTrueCount(object: simATACCount, adata: AnnData) -> AnnData:
    """Generate final count matrix with optional noise"""
    nCells = adata.n_obs
    nBins = adata.n_vars
    noise_mean = simATACget(object, "noise_mean")
    noise_sd = simATACget(object, "noise_sd")
    sparse_fac = simATACget(object, "sparse_fac")
    bin_means = adata.var["BinMean"].values
    lib_sizes = adata.obs["LibSize"].values
    
    # Calculate multiplication factors
    mean_sum = np.sum(bin_means)
    multi_fac = bin_means / mean_sum

    # Generate Poisson counts
    counts = np.zeros((nCells, nBins)) 
    for i in range(nCells):
        lambda_ = lib_sizes[i] * multi_fac * sparse_fac
        counts[i, :] = np.random.poisson(lambda_) 
    
    # Add Gaussian noise if specified
    if noise_sd > 0:
        noise = np.random.normal(loc=noise_mean, scale=noise_sd, size=(nCells, nBins))
        counts = np.round(counts + noise)
        counts[counts < 0] = 0
    
    # Store in AnnData
    adata.X = sp.csr_matrix(counts)
    return adata