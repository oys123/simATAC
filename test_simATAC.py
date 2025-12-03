import numpy as np
import scipy.sparse as sp
from anndata import AnnData
from .simATACCountClass import simATACCount
from .utils import newsimATACCount, setParameters,getCountFromh5, simATACCompare
from .simATACEstimate import simATACEstimate
from .simATACSimulate import simATACSimulate

def test_simATAC_pipeline():
    """测试完整的simATAC流程"""
    print("=== 开始simATAC流程测试 ===")
    
    # 1. 创建测试数据
    print("\n1. 创建测试数据...")
    np.random.seed(42)
    base_data = np.random.poisson(5, size=(600, 800))  # 基础信号
    peak_data = np.random.poisson(50, size=(600, 200))  # 高峰信号
    test_data = np.hstack([base_data, peak_data])
    sparse_data = sp.csr_matrix(test_data)
    adata = AnnData(sparse_data)
    
    # 2. 参数估计
    print("\n2. 参数估计...")
    obj = simATACEstimate(sparse_data)
    print("参数估计完成，对象类型:", type(obj))
    print("估计的参数:", obj)
    
    # 3. 模拟数据
    print("\n3. 数据模拟...")
    sim = simATACSimulate(obj)
    print(f"模拟数据形状: {sim.shape} (cells x bins)")
    
    # 4. 比较真实和模拟数据
    print("\n4. 数据比较...")
    simATACCompare(sim, adata, "test_results", "test_data")
    print("比较结果已保存到test_results目录")

    # 保存真实数据矩阵(密集格式)
    real_matrix_path = "test_results/real_data_matrix.csv"
    np.savetxt(real_matrix_path, adata.X.toarray(), delimiter=',', fmt='%.1f')
    
    # 保存模拟数据矩阵(密集格式) 
    sim_matrix_path = "test_results/sim_data_matrix.csv"
    np.savetxt(sim_matrix_path, sim.X.toarray(), delimiter=',', fmt='%.1f')
    
    print(f"真实数据矩阵(CSV格式)已保存到: {real_matrix_path}")
    print(f"模拟数据矩阵(CSV格式)已保存到: {sim_matrix_path}")
    
    """
    # 5. 测试从h5文件读取
    print("\n5. 测试h5文件读取...")
    try:
        # 这里需要替换为实际的h5文件路径
        h5_count = getCountFromh5("test_data.h5")
        print(f"从h5文件读取的数据形状: {h5_count.shape}")
    except FileNotFoundError:
        print("警告: 未找到test_data.h5文件，跳过h5测试")
    """
    print("\n=== 测试完成 ===")

'''def simATACGenerate(count: Optional[sp.spmatrix] = None, 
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
    return sim'''

if __name__ == "__main__":
    test_simATAC_pipeline()