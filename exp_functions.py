import numpy as np
from typing import List
from tqdm import tqdm

def __manhattan_distance(x, prototypes):
    return np.expand_dims(np.sum(np.abs(x-prototypes), axis=1),0)

def __euclidean_distance(x, prototypes):
    xx = np.sum(x**2)
    xp = -2 * x @ prototypes.T 
    pp = np.expand_dims(np.sum(prototypes**2, axis=1),0)

    return xx + xp + pp

def __winner(x, prototypes):
    dists = distance(x, prototypes)
    min_dist = np.min(dists)
    mask = []
    for a in dists:
        mask.append(1 * (a == min_dist))
       
    mask = np.array(mask[0]) 
    return mask

def __decision_function(mask, xlabel, plabels):
    a = 1 * (xlabel == plabels) * mask
    b = 1 * (xlabel != plabels) * mask
    return a - b

def __mask_out(mask, raw_shift):
    masked = []
    for m, shift in zip(mask, raw_shift):
        masked.append(m*shift)
    return np.array(masked)

def __update_prototypes(prototypes, psi, shift):
    deltas = []
    for delta_p, fac in zip(shift, psi):
        deltas.append(delta_p*fac)
        
    deltas = np.array(deltas)
    return np.array(prototypes+ deltas)

def __training_step(x, prototypes, xlabel, plabels, learning_rate):
    winning_mask      = __winner(x, prototypes)
    psi               = __decision_function(winning_mask, xlabel, plabels)
    raw_shift         = x - prototypes 
    masked_shift      = __mask_out(winning_mask, raw_shift)
    scaled_shift      = masked_shift // learning_rate
    updated_prototypes = __update_prototypes(prototypes, psi, scaled_shift)
    return updated_prototypes

def lvq_clear(x_train,
              x_targets, 
              prototypes, 
              prototype_labels, 
              seed, 
              lr_set: List, 
              manhattan, 
              epochs,
              show_tqdm):
    global distance
    if manhattan:
        distance = __manhattan_distance
    else:
        distance = __euclidean_distance
    np.random.seed(seed)
    epoch_set = np.arange(len(x_train))
    
    for epoch_index in range(epochs):
        np.random.shuffle(epoch_set)
        lr = lr_set[epoch_index]
        for x_index in tqdm(epoch_set, disable=not show_tqdm):
            evalx       = x_train[x_index]
            evalxc      = x_targets[x_index]
            prototypes  = __training_step(evalx, prototypes, evalxc, prototype_labels, lr)
            
    return prototypes


def __lvq_vanilla_step(x, prototypes, x_label, prototype_labels, lr):
    winning_mask      = __winner(x, prototypes)
    psi               = __decision_function(winning_mask, x_label, prototype_labels)
    raw_shift         = x - prototypes 
    masked_shift      = __mask_out(winning_mask, raw_shift)
    scaled_shift      = masked_shift * lr
    updated_prototypes = __update_prototypes(prototypes, psi, scaled_shift) 
    return updated_prototypes

def lvq_vanilla(x_train,
                x_targets, 
                prototypes, 
                prototype_labels, 
                seed, 
                manhattan, 
                epochs):
    global distance
    if manhattan:
        distance = __manhattan_distance
    else:
        distance = __euclidean_distance
    np.random.seed(seed)
    
    decreasing = True
    
    epoch_set = np.arange(len(x_train))
    lr = 0.01
    delta = (lr - 0.01)/epochs if decreasing else 0
    for _ in range(epochs):
        np.random.shuffle(epoch_set)
        
        for x_index in epoch_set:
            evalx       = x_train[x_index]
            evalxc      = x_targets[x_index]
            prototypes  = __lvq_vanilla_step(evalx, prototypes, evalxc, prototype_labels, lr)
        lr = lr - delta
    return prototypes