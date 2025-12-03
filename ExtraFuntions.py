import numpy as np
import scipy.sparse as sp
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Union, Dict, List
from anndata import AnnData
from pathlib import Path
from .simATACCountClass import simATACCount
from .simATACFunctions import setParameters, simATACget, newsimATACCount, checkValidity, setParameters
from .simATACEstimate import simATACEstimate
from .simATACSimulate import simATACSimulate

def simATACGenerate(count: Optional[sp.spmatrix] = None, 
                   object: Optional[simATACCount] = None,
                   default: bool = True,
                   verbose: bool = True,
                   **kwargs) -> AnnData:
    """合并参数估计和模拟步骤的主函数"""
    if object is None:
        object = newsimATACCount()
    
    if count is None:
        default = True
    
    if not default:
        object = simATACEstimate(count, object, verbose)
    
    object = setParameters(object, **kwargs)
    sim = simATACSimulate(object)
    return sim

def getCountFromSCE(sce: AnnData) -> sp.spmatrix:
    """从AnnData对象中提取计数矩阵"""
    if 'counts' in sce.layers:
        count = sce.layers['counts']
    else:
        print("Warning: counts layer is missing, using X matrix instead")
        count = sce.X
    
    if not sp.issparse(count):
        count = sp.csr_matrix(count)
    return count

def simBinMeans(x: float, c0: float, c1: float, c2: float) -> float:
    """多项式函数计算bin均值"""
    y = c0 + c1*x + c2*x**2
    return max(0, y)

def getCountFromh5(file: str) -> sp.spmatrix:
    """从HDF5文件读取数据并构建稀疏矩阵"""
    import h5py
    
    with h5py.File(file, 'r') as f:
        count_x = f['/AM/5000/idx'][:]
        count_y = f['/AM/5000/idy'][:]
        count_value = f['/AM/5000/count'][:]
        count_barcodeLen = f['/FM/barcodeLen'][:]
        count_binChrom = f['/AM/5000/binChrom'][:]
        count_binStart = f['/AM/5000/binStart'][:]
    
    nCells = len(count_barcodeLen)
    nBins = len(count_binChrom)
    
    # 生成区域名称
    bin_names = [f"{chrom.decode()}_{start}" 
                for chrom, start in zip(count_binChrom, count_binStart)]
    
    # 构建稀疏矩阵
    count = sp.csr_matrix((count_value, (count_x, count_y)), 
                         shape=(nCells, nBins))
    return count

def simATACgetBinary(adata: AnnData) -> sp.spmatrix:
    """将计数矩阵转换为二进制矩阵"""
    count_bin = adata.X.copy()
    count_bin[count_bin > 0] = 1
    return count_bin.tocsr()

def simATACgetPeakByCell(adata: AnnData, peak_num: int = 5000) -> sp.spmatrix:
    """提取高表达峰值的计数矩阵"""
    bin_mean = np.array(adata.X.mean(axis=1)).flatten()
    peak_index = np.argsort(bin_mean)[-peak_num:]
    count_peak = adata.X[peak_index, :]
    return count_peak.tocsr()

def getBin(region: List[str], bin_names: List[str]) -> str:
    """将基因组区域映射到bin索引"""
    chrom, start, end = region
    start = int(start)
    end = int(end)
    
    start_bin = start // 5000
    end_bin = end // 5000
    
    bed_names = [f"{chrom}:{i*5000+1}-{(i+1)*5000}" 
                for i in range(start_bin, end_bin+1)]
    
    bed_index = [str(i) for i, name in enumerate(bin_names) if name in bed_names]
    return ":".join(bed_index)

def simATACgetFeatureByCell(adata: AnnData, bed_file: str) -> sp.spmatrix:
    """提取与BED文件指定区域重叠的计数矩阵"""
    bin_names = adata.var_names.tolist()
    
    bed_df = pd.read_csv(bed_file, sep='\t', header=None, 
                        names=['chr', 'start', 'end'])
    
    bed_indices = []
    for _, row in bed_df.iterrows():
        indices = getBin([row['chr'], str(row['start']), str(row['end'])], bin_names)
        if indices:
            bed_indices.extend(indices.split(':'))
    
    bed_indices = list(set(bed_indices))  # 去重
    bed_indices = [int(i) for i in bed_indices if i]
    
    return adata.X[bed_indices, :].tocsr()

def simATACCompare(sim: AnnData, real: AnnData, address: str, name: str):
    """比较真实和模拟数据的多个指标"""
    Path(address).mkdir(parents=True, exist_ok=True)
    
    # 计算各项指标
    sim_lib_size = np.log2(np.array(sim.X.sum(axis=0)).flatten() + 1)
    real_lib_size = np.log2(np.array(real.X.sum(axis=0)).flatten() + 1)
    
    # 绘图设置
    plt.figure(figsize=(10, 8))
    sns.set(style="whitegrid")
    
    # 1. 文库大小比较
    df = pd.DataFrame({
        'group': ['Real']*len(real_lib_size) + ['Simulated']*len(sim_lib_size),
        'value': np.concatenate([real_lib_size, sim_lib_size])
    })
    
    plt.figure()
    sns.boxplot(x='group', y='value', data=df, palette=['#00AFBB', '#FC4E07'])
    plt.title(name, fontsize=24)
    plt.ylabel('log2(library size)', fontsize=24)
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.savefig(f"{address}/{name}_library_size_boxplot.png")
    plt.close()
    
    # 2. Bin稀疏度比较
    real_bin_sparsity = np.array((real.X == 0).sum(axis=1)).flatten() / real.shape[1]
    sim_bin_sparsity = np.array((sim.X == 0).sum(axis=1)).flatten() / sim.shape[1]
    
    df = pd.DataFrame({
        'group': ['Real']*len(real_bin_sparsity) + ['Simulated']*len(sim_bin_sparsity),
        'value': np.concatenate([real_bin_sparsity, sim_bin_sparsity])
    })
    
    plt.figure()
    sns.boxplot(x='group', y='value', data=df, palette=['red', 'blue'])
    plt.title(name, fontsize=24)
    plt.ylabel('Bin sparsity', fontsize=24)
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.savefig(f"{address}/{name}_bin_sparsity_boxplot.png")
    plt.close()
    
    # 3. 相关性分析
    if sim.shape[1] == real.shape[1]:
        real_bin_mean = np.array(real.X.mean(axis=1)).flatten()
        sim_bin_mean = np.array(sim.X.mean(axis=1)).flatten()
        
        real_nzp = np.array((real.X != 0).mean(axis=1)).flatten()
        sim_nzp = np.array((sim.X != 0).mean(axis=1)).flatten()
        
        # 保存相关性结果
        with open(f"{address}/{name}_correlation.txt", "w") as f:
            f.write("Name\tParameter\tPearson_correlation\n")
            
            # Bin均值相关性
            mask = real_nzp <= 0.8
            corr = np.corrcoef(real_bin_mean[mask], sim_bin_mean[mask])[0,1]
            f.write(f"{name}\tBinMeanCor<=0.8\t{corr}\n")
            
            # 非零比例相关性
            corr = np.corrcoef(real_nzp, sim_nzp)[0,1]
            f.write(f"{name}\tNZeroPropCor\t{corr}\n")