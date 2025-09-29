import numpy as np 
from time import time 
import argparse

from sklearn import datasets
from copy import deepcopy
from sklearn.preprocessing import MinMaxScaler, normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from exp_functions import lvq_vanilla
from helper_functions import pickle_results, predict, get_memory
from encrypted_functions import lvq_encrypted

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--seed', type=int, default=1337)
parser.add_argument('--data', type=str, default='iris')
parser.add_argument('--use_gpu', action=argparse.BooleanOptionalAction, default=False)
#parser.add_argument('--comp_stats', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--manhattan', action=argparse.BooleanOptionalAction, default=False)
parser.add_argument('--num_p', type=int, default=1)
parser.add_argument('--bounds', type=int, default=19)
parser.add_argument('--epochs', type=int, default=5)
parser.add_argument('--lr_start', type=int, default=5)
parser.add_argument('--tqdm', action=argparse.BooleanOptionalAction, default=False)
parser.add_argument('--encrypt', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--test_size', type=float, default=0.2)
parser.add_argument('--static_lr', type=int, default=0)
args = parser.parse_args()

######################################
#                                    #
#           Configuration            #
#                                    #
######################################

# Choose between 'iris' or 'wine' DEFAULT = "iris"
data_name = args.data  

# Random Seed DEFAULT = 1337
seed = args.seed 

# GPU usage DEFAULT = FALSE NOT IMPLEMENTED RN
gpu = args.use_gpu

# Distance Measure DEFAULT = FALSE
manhattan_dist = args.manhattan

# number prototypes per class DEFAULT = 1 NOT IMPLEMENTED YET
number_prototypes = args.num_p

# setting bounds for scaling DEFAULT = 19
bounds = args.bounds

# setting epochs for training DEFAULT = 5
epochs = args.epochs

# progress bar output
show_tqdm = args.tqdm

# run with encryption
do_encrypt = args.encrypt

# seed numpy
np.random.seed(seed)

# distance string for protocol
distance_used = "Manhattan" if manhattan_dist else "Euclidean"

# test_size for split of dataset
test_size = args.test_size

# static learning rate
static_lr = args.static_lr

print(f"""Starting Experiment with Parameters
      --------------------------------------
      data_name          = {data_name}
      bounds             = {bounds}
      epochs             = {epochs}
      manhattan_distance = {manhattan_dist}
      seed               = {seed}
      lr_start           = {args.lr_start}""")

######################################
#                                    #
#         Data Preparation           #
#                                    #
######################################

###############################################################
#
# x_scaled_train     - traindata scaled     (array int)
# x_normalized_train - traindata normalized (array float) 
# x_scaled_test      - testdata scaled      (array int)
# x_normalized_test  - testdata normalized  (array float)
# x_targets_train     - traintargets for x
# x_targets_test      - testtargets for x
# prototypes_scaled     - prototypes scaled (array int)
# prototypes_normalized - prototypes normalized (array float)
# prototype_labels      - labels for prototypes 
#
###############################################################


if data_name == "iris":
    data_loaded = datasets.load_iris()  
elif data_name == "wine":
    data_loaded = datasets.load_wine()
elif data_name == "cancer":
    data_loaded = datasets.load_breast_cancer()
else:
    raise ValueError(f"Choose different data_name! Chosen was {data_name}")

######## Normalize #######
x_normalized_train = normalize(data_loaded["data"])
x_targets_train    = data_loaded["target"]

######### Scaling ########
scaler = MinMaxScaler((-bounds, bounds))
x_scaled_train = scaler.fit_transform(x_normalized_train).astype(int)

dataset_normalized = list(zip(x_normalized_train, x_targets_train))
dataset_scaled = list(zip(x_scaled_train, x_targets_train))

train_set_normalized, test_set_normalized = train_test_split(dataset_normalized, test_size=test_size, random_state=seed)
train_set_scaled, test_set_scaled = train_test_split(dataset_scaled, test_size=test_size, random_state=seed)

x_scaled_train, x_targets_train = zip(*train_set_scaled)
x_normalized_train, x_targets_train = zip(*train_set_normalized)
x_scaled_test, x_targets_test = zip(*test_set_scaled)
x_normalized_test, x_target_test = zip(*test_set_normalized)

######## Prototypes #########
prototypes_scaled = []
prototypes_normalized = []
prototype_labels = []

#np.random.seed(seed)
#shuffled = list(zip(dataset_scaled, dataset_normalized))

#np.random.shuffle(shuffled)

for i in np.random.permutation(np.arange(len(dataset_normalized))):
    s, c = dataset_scaled[i]    # s => x_scaled
    n, c = dataset_normalized[i] # n => x_norm
    
    if c not in prototype_labels:
        p_scaled = deepcopy(s)
        p_norm   = deepcopy(n)
        prototypes_scaled.append(p_scaled)
        prototypes_normalized.append(p_norm)
        prototype_labels.append(c)

prototype_data = list(zip(prototypes_scaled, prototypes_normalized, prototype_labels))
prototype_data.sort(key=lambda x: x[2])

prototypes_scaled = []
prototypes_normalized = []
prototype_labels = []

for p in prototype_data:
    ps, pn, pl = p
    prototypes_scaled.append(ps)
    prototypes_normalized.append(pn)
    prototype_labels.append(pl)

prototypes_normalized = np.array(prototypes_normalized)
prototypes_scaled = np.array(prototypes_scaled)

######## setting up learning parameters #########
if static_lr <= 0:

    lr_max = bounds
    lr_start = args.lr_start
    lr_delta = (lr_max-lr_start)//epochs

    if lr_delta > 0:
        input_set_lr = [lr_start + i*lr_delta for i in range(epochs)]
    else: 
        input_set_lr = list(range(lr_max-epochs+1, bounds+1))

    if any(map(lambda x: x < 1, input_set_lr)):
        raise ValueError(f"Configuration produces invalid learning rates, i.e. {input_set_lr}. Either increase epochs, decrease {lr_start=} or use a static learning rate static_lr.")
else: 
    input_set_lr = [static_lr for _ in range(epochs)]

######################################
#                                    #
#            Experiments             #
#                                    #
######################################

########## Encrypted LVQ #############

if do_encrypt:
    memory_start = get_memory()

    prototypes_exp_enc, times = lvq_encrypted(x_train_scaled=x_scaled_train, 
                                              prototypes=prototypes_scaled, 
                                              x_targets=x_targets_train, 
                                              proto_labels=prototype_labels, 
                                              input_set_lr=input_set_lr, 
                                              epochs=epochs, 
                                              manhattan=manhattan_dist,
                                              seed=seed,
                                              show_tqdm=show_tqdm,
                                              gpu=gpu)
    memory_stop = get_memory()

    memory = (memory_stop-memory_start)//1024**2

    ########### Evaluation ###############

    predictions = predict(x_scaled_test, prototypes_exp_enc)
    accuracy = accuracy_score(x_targets_test, predictions)

    exp_data = {"dataset": data_name,
                "seed": seed,
                "memory": memory,
                "accuracy": float(accuracy),
                "use_gpu": gpu,
                "time_complete": times["elapsed_full"],
                "time_circuit": times["elapsed_circuit"],
                "time_keygen": times["elapsed_keygen"],
                "bounds": [-bounds, bounds],
                "distance": distance_used,
                "epochs": epochs,
                "learning_rate": input_set_lr}

    path_exp = pickle_results(prototypes_exp_enc, exp_data, "encrypted")


########### Integer LVQ ###############
if not do_encrypt:
    path_exp = None

memory_start = get_memory()

prototypes_exp_clear, times = lvq_encrypted(x_train_scaled=x_scaled_train, 
                                            prototypes=prototypes_scaled, 
                                            x_targets=x_targets_train, 
                                            proto_labels=prototype_labels, 
                                            input_set_lr=input_set_lr, 
                                            epochs=epochs,
                                            manhattan=manhattan_dist, 
                                            seed=seed,
                                            encrypt=False)

memory_stop = get_memory()
memory = (memory_stop-memory_start)//1024**2

# Testing
predictions_clear_int = predict(x_scaled_test, prototypes_exp_clear)
accuracy_clear_int = accuracy_score(x_target_test, predictions_clear_int)

exp_data = {"dataset": data_name,
            "seed": seed,
            "memory": memory,
            "accuracy": float(accuracy_clear_int),
            "use_gpu": gpu,
            "time_complete": times["elapsed_full"],
            "time_circuit": -1,
            "time_keygen": -1,
            "bounds": [-bounds, bounds],
            "distance": distance_used,
            "epochs": epochs,
            "learning_rate": input_set_lr}

pickle_results(prototypes_exp_clear, exp_data, "lvq_integer", path_exp=path_exp)

############ Vanilla LVQ ##############

# Training
memory_start = get_memory()
time_start_vanilla = time()
prototypes_normalized_trained = lvq_vanilla(x_normalized_train, 
                                            x_targets_train, 
                                            prototypes_normalized, 
                                            prototype_labels, 
                                            seed, 
                                            manhattan_dist, 
                                            epochs)

time_end_vanilla = time()
time_clear_elapsed = time_end_vanilla - time_start_vanilla

memory_stop = get_memory()
memory = (memory_stop - memory_start)//1024**2

# Testing
predictions_vanilla = predict(x_normalized_test, prototypes_normalized_trained)
accuracy_vanilla = accuracy_score(x_targets_test, predictions_vanilla)

exp_data = {"dataset": data_name,
            "seed": seed,
            "memory": memory,
            "accuracy": float(accuracy_vanilla),
            "use_gpu": gpu,
            "time_complete": time_clear_elapsed,
            "time_circuit": -1,
            "time_keygen": -1,
            "bounds": [-bounds, bounds],
            "distance": distance_used,
            "epochs": epochs,
            "learning_rate": input_set_lr}
print(accuracy_vanilla)
pickle_results(prototypes_normalized, exp_data, "lvq_vanilla", path_exp)

