from dataclasses import asdict
from typing import Any, Dict, List, Optional, Union
from .simATACCountClass import simATACCount

def newsimATACCount(**kwargs) -> simATACCount:
    """Create a new simATACCount object.
    
    Args:
        **kwargs: Variables to set simATACCount object parameters.
        
    Returns:
        The new simATACCount object.
        
    Example:
        >>> obj = newsimATACCount()
        >>> obj = newsimATACCount(nCells=500, noise_mean=-0.3, noise_sd=0.3)
    """
    obj = simATACCount()
    if kwargs:
        obj = setParameters(obj, **kwargs)
    return obj

def setParameters(obj: simATACCount, update: Optional[Dict[str, Any]] = None, **kwargs) -> simATACCount:
    """Set parameters of the input simATACCount object.
    
    Args:
        obj: Input simATACCount object.
        update: Dictionary of parameters to update.
        **kwargs: Additional parameters to set.
        
    Returns:
        simATACCount object with updated parameters.
        
    Example:
        >>> obj = newsimATACCount()
        >>> obj = setParameters(obj, {"nCells": 500}, noise_mean=-0.3, noise_sd=0.3)
    """
    if not isinstance(obj, simATACCount):
        raise TypeError("Input object must be of type simATACCount")
        
    if update is not None and not isinstance(update, dict):
        raise TypeError("update must be a dictionary or None")
        
    # Merge update and kwargs
    params = {}
    if update:
        params.update(update)
    if kwargs:
        params.update(kwargs)
        
    # Update object attributes
    for name, value in params.items():
        if not isinstance(name, str):
            raise TypeError("Parameter name must be a string")
        if hasattr(obj, name):
            setattr(obj, name, value)
        else:
            raise AttributeError(f"'{name}' is not a valid parameter for simATACCount")
            
    # Validate the object
    valid = checkValidity(obj)
    if valid is not True:
        raise ValueError(f"Invalid parameters: {valid}")
        
    return obj

def getParameters(obj: simATACCount, names: List[str]) -> Dict[str, Any]:
    """Get the value of input variables from simATACCount object.
    
    Args:
        obj: Input simATACCount object.
        names: List of parameter names.
        
    Returns:
        Dictionary of parameter values.
        
    Example:
        >>> obj = newsimATACCount()
        >>> params = getParameters(obj, ["nCells", "species", "nBins"])
    """
    if not isinstance(obj, simATACCount):
        raise TypeError("Input object must be of type simATACCount")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise TypeError("names must be a list of strings")
        
    return {name: getattr(obj, name) for name in names}

def simATACget(obj: simATACCount, name: str) -> Any:
    """Get the value of a single variable from input simATACCount object.
    
    Args:
        obj: Input simATACCount object.
        name: Name of the parameter.
        
    Returns:
        Value of the input parameter.
        
    Example:
        >>> obj = newsimATACCount()
        >>> nBins = simATACget(obj, "nBins")
    """
    if not isinstance(obj, simATACCount):
        raise TypeError("Input object must be of type simATACCount")
    if not isinstance(name, str):
        raise TypeError("Parameter name must be a string")
        
    return getattr(obj, name)

def checkValidity(obj: simATACCount) -> Union[bool, Dict[str, str]]:
    """Check the validity of simATACCount object parameters.
    
    Args:
        obj: Input simATACCount object.
        
    Returns:
        True if all parameters are valid, otherwise dictionary of invalid parameters.
    """
    if not isinstance(obj, simATACCount):
        raise TypeError("Input object must be of type simATACCount")
        
    params = asdict(obj)
    errors = {}
    
    # Define validation checks
    checks = {
        "nBins": lambda x: isinstance(x, int) and x > 0,
        "nCells": lambda x: isinstance(x, int) and x > 0,
        "species": lambda x: isinstance(x, str) and len(x) > 0,
        "seed": lambda x: isinstance(x, int),
        "default": lambda x: isinstance(x, bool),
        "bin_coordinate_file": lambda x: isinstance(x, str) and len(x) > 0,
        "lib_mean1": lambda x: isinstance(x, (int, float)) and x >= 0,
        "lib_mean2": lambda x: isinstance(x, (int, float)) and x >= 0,
        "lib_sd1": lambda x: isinstance(x, (int, float)) and x >= 0,
        "lib_sd2": lambda x: isinstance(x, (int, float)) and x >= 0,
        "lib_prob": lambda x: isinstance(x, (int, float)) and 0 <= x <= 1,
        "non_zero_pro": lambda x: isinstance(x, (int, float)) and 0 <= x <= 1,
        "mean_coef0": lambda x: isinstance(x, (int, float)),
        "mean_coef1": lambda x: isinstance(x, (int, float)),
        "mean_coef2": lambda x: isinstance(x, (int, float)),
        "noise_mean": lambda x: isinstance(x, (int, float)),
        "noise_sd": lambda x: isinstance(x, (int, float)),
        "sparse_fac": lambda x: isinstance(x, (int, float)) and x >= 0
    }
    
    # Perform checks
    for param, check in checks.items():
        if not check(params[param]):
            errors[param] = f"Invalid value: {params[param]}"
    
    return True if not errors else errors