import numpy as np
from helper_functions import predict
from sklearn.metrics import accuracy_score

def __manhattan_distance(x, prototypes):
    return np.sum(np.abs(x-prototypes), axis=1).squeeze()

def __euclidean_distance(x, prototypes):
    return np.sum((x-prototypes)**2, axis=1).squeeze()

def __winner(x, prototypes):
    dists = distance(x, prototypes)
    return np.argmin(dists)

def __lvq_vanilla_step(x, prototypes, x_label, prototype_labels, lr):
    w_index = __winner(x, prototypes)
    psi     = 1
    if prototype_labels[w_index] != x_label:
        psi = -1 
    scaled_shift        = psi*(x-prototypes[w_index]) * lr
    prototypes[w_index] = prototypes[w_index] + scaled_shift
    return prototypes

def lvq_vanilla(x_train,
                x_targets, 
                prototypes, 
                prototype_labels, 
                seed, 
                manhattan, 
                epochs,
                x_test,
                x_test_targ,
                use_static_lr):
    global distance
    accuracies_train = []
    accuracies_test  = []
    if manhattan:
        distance = __manhattan_distance
    else:
        distance = __euclidean_distance
        
    np.random.seed(seed)
        
    epoch_set = np.arange(len(x_train))
    lr = 0.0075 if use_static_lr else 0.01
    delta = 0 if use_static_lr else (lr - 0.001)/epochs 
    for _ in range(epochs):
        np.random.shuffle(epoch_set)
        
        for x_index in epoch_set:
            evalx       = x_train[x_index]
            evalxc      = x_targets[x_index]
            prototypes  = __lvq_vanilla_step(evalx, prototypes, evalxc, prototype_labels, lr)
        predictions_test  = predict(x_test, prototypes, distance)
        accuracy_test     = accuracy_score(x_test_targ, predictions_test)
        predictions_train = predict(x_train, prototypes, distance)
        accuracy_train    = accuracy_score(x_targets, predictions_train)        
        lr = lr - delta
        
        accuracies_train.append(float(accuracy_train))
        accuracies_test.append(float(accuracy_test))
        
    print("VANILLA LVQ")
    print("Train:", accuracies_train)
    print("Test:", accuracies_test)
    return prototypes, accuracies_train, accuracies_test
