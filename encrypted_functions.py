from itertools import product
from time import time 
import numpy as np
from concrete import fhe, compiler
from tqdm import tqdm
from helper_functions import predict
from sklearn.metrics import accuracy_score

def lvq_encrypted(x_train_scaled, 
                  prototypes, 
                  x_targets, 
                  proto_labels, 
                  input_set_lr, 
                  epochs, 
                  manhattan, 
                  seed,
                  x_test,
                  x_test_targ,
                  encrypt=True,
                  gpu=False,
                  show_tqdm=False):
    
    global distance 
    distance = manhattan_distance if manhattan else euclidean_distance
    accuracies_test  = []
    accuracies_train = []
    ######################################
    #                                    #
    #           Compilation              #
    #         Key Generation             #
    #           Encryption               #
    #                                    #
    ######################################
    start = time()
    
    
    if encrypt:
        inputset = list(product(x_train_scaled, [prototypes], x_targets, [proto_labels], input_set_lr))
        
        if gpu:
            print("Compilation...")
            print("GPU available ", compiler.check_gpu_available())
            circuit = training_step.compile(inputset, show_statistics=False, use_gpu=gpu)
            print("GPU activated ", compiler.check_gpu_enabled())
        else:
            print("Compilation...")
            circuit = training_step.compile(inputset, show_statistics=False)
        time_circuit = time()

        print("Key generation...")
        circuit.keygen()

        time_keygen = time()

        # Encrypting dataset and targets
        print("Encrypting Data...")
        x_enc_train_data = []
        x_enc_train_targ = []
        for x, xc in zip(x_train_scaled, x_targets):
            x_enc_data, p_enc_data, x_enc_targ, p_enc_labels, _ = circuit.encrypt(x, 
                                                                                  prototypes, 
                                                                                  xc, 
                                                                                  proto_labels, 
                                                                                  input_set_lr[0])
            x_enc_train_data.append(x_enc_data)
            x_enc_train_targ.append(x_enc_targ)

        print("Encrypting Learning Rates")

        lr_enc_set = []
        for lr in input_set_lr:
            _, _, _, _, lr_enc = circuit.encrypt(x, 
                                                 prototypes, 
                                                 xc, 
                                                 proto_labels, 
                                                 lr)
            lr_enc_set.append(lr_enc)
    else:
        time_circuit = start - 1   
        time_keygen  = 0
    
    ######################################
    #                                    #
    #             Training               #
    #                                    #
    ######################################
    
    if not encrypt:
        p_enc_data       = prototypes 
        p_enc_labels     = proto_labels
        x_enc_train_data = x_train_scaled
        x_enc_train_targ = x_targets
        lr_enc_set       = input_set_lr
        
    epoch_set = np.arange(len(x_enc_train_data))
    
    evalp  = p_enc_data
    evalpl = p_enc_labels
    
    print("training...")
    np.random.seed(seed)
    
    if encrypt: 
        for epoch_index in range(epochs):
            np.random.shuffle(epoch_set)
            print(f"Computing epoch {epoch_index}")
            lr = lr_enc_set[epoch_index]
            for x_index in tqdm(epoch_set, disable=not show_tqdm):
                evalx  = x_enc_train_data[x_index]
                evalxc = x_enc_train_targ[x_index]
                evalp  = circuit.run(evalx, evalp, evalxc, evalpl, lr)
                #evalp  = circuit.decrypt(evalp)
                #_, evalp, _, _, _  = circuit.encrypt(x_train_scaled[0], evalp, x_targets[0], proto_labels, input_set_lr[0])
                
            evalp              = circuit.decrypt(evalp)
            predictions_test   = predict(x_test, evalp)
            accuracy_test      = accuracy_score(x_test_targ, predictions_test)
            predictions_train  = predict(x_train_scaled, evalp) 
            accuracy_train     = accuracy_score(predictions_train, x_targets)
            _, evalp, _, _, _  = circuit.encrypt(x_train_scaled[0], evalp, x_targets[0], proto_labels, input_set_lr[0])
            
            print(f"For epoch {epoch_index} test {accuracy_test=}")
            print(f"For epoch {epoch_index} test {accuracy_train=}")
            accuracies_test.append(float(accuracy_test))
            accuracies_train.append(float(accuracy_train))
            
        prototypes_clear = circuit.decrypt(evalp)
                
    else:
        for epoch_index in range(epochs):
            np.random.shuffle(epoch_set)
            print(f"Computing epoch {epoch_index}")
            lr = lr_enc_set[epoch_index]
            for x_index in tqdm(epoch_set, disable=not show_tqdm):
                evalx  = x_enc_train_data[x_index]
                evalxc = x_enc_train_targ[x_index]
                evalp  = training_step(evalx, evalp, evalxc, evalpl, lr)    
                
            predictions_test = predict(x_test, evalp)
            accuracy_test    = accuracy_score(x_test_targ, predictions_test)
            print(f"For epoch {epoch_index} test {accuracy_test=}")
            predictions_train = predict(x_test, evalp)
            accuracy_train    = accuracy_score(x_test_targ, predictions_test)
            print(f"For epoch {epoch_index} test {accuracy_train=}")
            accuracies_test.append(float(accuracy_test))
            accuracies_train.append(float(accuracy_train))
    
    end=time()
    elapsed_full = end - start
    elapsed_circuit = time_circuit - start 
    elapsed_keygen  = time_keygen - time_circuit
    
    times = {"elapsed_full" : elapsed_full,
             "elapsed_circuit": elapsed_circuit,
             "elapsed_keygen": elapsed_keygen}
    
    if not encrypt:
        prototypes_clear = evalp
    
    return prototypes_clear, times, accuracies_train, accuracies_test
    
    
######################################
#                                    #
#        Circuit Definition          #
#                                    #
######################################

def manhattan_distance(x, prototypes):
    return np.expand_dims(np.sum(np.abs(x-prototypes), axis=1),0)

def euclidean_distance(x, prototypes):
    xx = np.sum(x**2)
    xp = -2 * x @ prototypes.T 
    pp = np.expand_dims(np.sum(prototypes**2, axis=1),0)
    
    return xx + xp + pp

def winner(x, prototypes):
    dists = distance(x, prototypes)
    min_dist = np.min(dists)
    mask = []
    for a in dists:
        mask.append(1 * (a == min_dist))
       
    mask = fhe.array(mask[0]) 
    return mask

def decision_function(mask, xlabel, plabels):
    a = 1 * (xlabel == plabels) * mask
    b = 1 * (xlabel != plabels) * mask
    return a - b

def mask_out(mask, raw_shift):
    masked = []
    for m, shift in zip(mask, raw_shift):
        masked.append(m*shift)
    return fhe.array(masked)

def update_prototypes(prototypes, psi, shift):
    deltas = []
    for delta_p, fac in zip(shift, psi):
        deltas.append(delta_p*fac)
        
    deltas = fhe.array(deltas)
    return fhe.array(prototypes+ deltas)


compiler_config = {"x": "encrypted", 
                   "prototypes": "encrypted", 
                   "xlabel": "encrypted", 
                   "plabels": "encrypted", 
                   "learning_rate": "encrypted"}

@fhe.compiler(compiler_config)
def training_step(x, prototypes, xlabel, plabels, learning_rate):
    winning_mask      = winner(x, prototypes)
    psi               = decision_function(winning_mask, xlabel, plabels)
    raw_shift         = x - prototypes 
    masked_shift      = mask_out(winning_mask, raw_shift)
    scaled_shift      = fhe.multivariate(lambda vec, lr: vec // lr)(masked_shift, learning_rate)
    updated_prototypes = update_prototypes(prototypes, psi, scaled_shift)
    return updated_prototypes