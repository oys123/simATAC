from dataclasses import dataclass
import random
from typing import Optional

@dataclass
class simATACCount:
    """Class that holds parameters for the count matrix of simATAC simulation.
    
    Attributes:
        nBins: The bin number to simulate.
        nCells: The cell number to simulate.
        seed: Seed to use for generating random numbers.
        default: Whether to use default parameters (True) or learn from data (False)
        species: The species of the input cells ("hg38", "hg19", "mm9", or "mm10")
        bin_coordinate_file: Path to file containing bins' coordinates (format: "chr start end")
        lib_mean1: Mean for first component of library size bimodal Gaussian
        lib_mean2: Mean for second component of library size bimodal Gaussian
        lib_sd1: SD for first component of library size bimodal Gaussian
        lib_sd2: SD for second component of library size bimodal Gaussian
        lib_prob: Probability for first component in bimodal Gaussian
        non_zero_pro: Proportion of non-zero cells per bin
        mean_coef0: Coefficient of power zero variable in polynomial function
        mean_coef1: Coefficient of power one variable in polynomial function
        mean_coef2: Coefficient of power two variable in polynomial function
        noise_mean: Gaussian mean to be added as noise
        noise_sd: Gaussian SD to be added as noise
        sparse_fac: Sparsity factor multiplied to Poisson input
    """
    nBins: int = 642098
    nCells: int = 500
    seed: int = random.randint(1, 100000)
    default: bool = True
    species: str = "hg37"
    bin_coordinate_file: str = "None"
    lib_mean1: float = 13.60503
    lib_mean2: float = 14.93826
    lib_sd1: float = 1.745264
    lib_sd2: float = 1.009923
    lib_prob: float = 0.5257138
    non_zero_pro: float = 1
    mean_coef0: float = 0.002822035
    mean_coef1: float = 0.6218985
    mean_coef2: float = 1.976122
    noise_mean: float = 0
    noise_sd: float = 0
    sparse_fac: float = 1