import os 
import psutil
from pathlib import Path
from typing import List, Dict, Callable
import numpy as np
import sys
import yaml

def get_memory():
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info().rss 
    return mem_info

def pickle_results(prototypes: List, exp_data: Dict, exp_type: str, path_exp=None):
    """ 
    pickles `prototypes` and experiment data
    
    Paramaters:
    ----------
    prototypes: np.array or List
        prototypes which are to be pickled

    exp_data: dict
        dictionary including keys on
        - dataset ["iris"/"wine"]
        - memory: memory-consumption in megabytes
        - accuracy: performance of the model
        - use_gpu: is GPU used
        - time_complete: time elapsed in seconds from building dataset to finished training
        - time_circuit: time elapsed in seconds compiling the circuit
        - time_keygen: time elapsed in seconds computing keys
        - bounds: pre-configured bounds for the value scaling of the data
        - distance: distance measure used ["Euclidean"/"Manhattan"]
        
    
    Returns: 
    --------
    None
    """

    if not path_exp:
        root = Path(".")
        path_results = root / "results"
        path_results_dataset = path_results / exp_data["dataset"]

        if not os.path.isdir(path_results):
            os.mkdir(path_results)

        if not os.path.isdir(path_results_dataset):
            os.mkdir(path_results_dataset)

        experiment_nr = len(os.listdir(path_results_dataset))

        path_exp = path_results_dataset / f"exp_{str(experiment_nr)}"

        if not os.path.isdir(path_exp):
            os.mkdir(path_exp)

    path_yml = path_exp / f"{exp_type}_exp_data.yml"
    path_np  = path_exp / f"{exp_type}_prototypes"
    
    with open(path_yml, "w") as f:
        yaml.dump(exp_data, f)
    np.save(path_np, prototypes)
    
    return path_exp


def predict(data: List, prototypes: List, distance: Callable) -> np.ndarray:
    """
    Given a set of learned prototypes where the classes are positionally encoded, the predictions are made on LVQ 1-nearest neighbor method.
     
    Currently, given we have 3 classes `prototypes[i]` refers to the `i`-th class

    Parameters:
    -----------
    data: List or np.ndarray
        is the set of data which should be predicted

    prototypes: Lost or np.ndarray
        containing the prototypes

    Returns:
    ----------
    predictions: List
        list of labels predicted on the data based on the prototypes
    """
    predictions = []
    for x in data:
        min_dist = sys.maxsize
        prediction = 0
        for i,p in enumerate(prototypes):
            dist = np.sum((x-p)**2)
            if dist < min_dist:
                prediction = i 
                min_dist = dist
        predictions.append(prediction)
    return predictions