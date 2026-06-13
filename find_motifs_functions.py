# Define a function that computes the gc content of a list of sequences
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import subprocess
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
sys.path.append('/home/ktsomakian/histone_modification_network/models')
import torchvision
import torchvision.transforms as transforms

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import numpy as np

from sklearn.metrics import r2_score
from torch.optim.lr_scheduler import StepLR
from torch.optim.lr_scheduler import CosineAnnealingLR

import data_preprocessing_functions as prepro

from trainers import histonCNN_trainer_without_sequence_module
from models import histonCNN_with_fine_no_sequence_module
from sklearn.preprocessing import PowerTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, roc_curve

from early_stopage import EarlyStopping
import os


from models import simple_ffn
from trainers import simple_trainer, simple_trainer_with_embed, seqCNN_trainer
from models import simple_multi_dimensional_cnn, seqCNN


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import logomaker

from sklearn.metrics import pairwise_distances
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from collections import defaultdict

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from collections import Counter
import itertools
import numpy as np



def one_hot_encode_sequence_list(sequence_list):
    encoded_sequence_list = []
    unique_nucleotides = sorted(set("".join(sequence_list)))
    nucleotides_to_index = {char: idx for idx, char in enumerate(unique_nucleotides)}
    num_chars = len(nucleotides_to_index)
   

    for sequence in sequence_list:
        one_hot = np.zeros((len(sequence), num_chars), dtype=int)

        for i, char in enumerate(sequence):
            if char in nucleotides_to_index:
                one_hot[i, nucleotides_to_index[char]] = 1
            else:
                raise ValueError(f"Character '{char}' not found in char_to_index.")
        encoded_sequence_list.append(one_hot.T)
    
    return torch.tensor(encoded_sequence_list).float()



def gc_content(sequences):
    """
    Compute overall GC content across all sequences.

    Args:
        sequences (list of str): DNA sequences

    Returns:
        float: GC content (0-1)
    """
    total_gc = 0
    total_len = 0

    for seq in sequences:
        seq = seq.upper()

        total_gc += seq.count("G") + seq.count("C")
        total_len += len(seq)

    if total_len == 0:
        return 0.0

    return total_gc / total_len

def recover_encoding_scheme(sequence, one_hot):
    """
    sequence: str of length L
    one_hot: torch.Tensor or np.ndarray of shape (num_chars, L)
    """
    scheme = {}

    for pos, nucleotide in enumerate(sequence):
        index = one_hot[:, pos].argmax()
        index = int(index)

        if nucleotide in scheme:
            if scheme[nucleotide] != index:
                raise ValueError(
                    f"Inconsistent encoding for nucleotide '{nucleotide}'"
                )
        else:
            scheme[nucleotide] = index

    return scheme


import random


# Define a function that generates fake data to test the model
def generate_sequences_with_without_motif(motif, n, seq_length=30):

    bases = ["A", "C", "G", "T"]
    motif = motif.upper()
    mlen = len(motif)

    def random_seq(length):
        return "".join(random.choices(bases, k=length))

    positives = []
    negatives = []

    # Generate positives (with motif embedded)
    for _ in range(n):
        seq = list(random_seq(seq_length))

        # choose random insertion position
        pos = random.randint(0, seq_length - mlen)

        # insert motif
        seq[pos:pos+mlen] = motif

        positives.append("".join(seq))

    # Generate negatives (reject if motif appears)
    while len(negatives) < n:
        seq = random_seq(seq_length)

        if motif not in seq:
            negatives.append(seq)

    return positives, negatives


def get_top_activating_subsequences(model, conv_layer, sequences, top_fraction=0.05):
    model.eval()
    device = next(model.parameters()).device  # detect model device
    sequences_tensor = torch.tensor(sequences, dtype=torch.float32).to(device) #This is the one hot encoded sequence tensor
    
    with torch.no_grad():
        activations = conv_layer(sequences_tensor)  # Retrieve the aactivations(The output of the first convolution layer) shape: (batch, num_filters, L_out)
        activations = activations.cpu().numpy()  # move to CPU for numpy
    
    num_filters = activations.shape[1]
    kernel_size = conv_layer.kernel_size[0]
    
    top_subseqs = {i: [] for i in range(num_filters)} #Initialize a dictionary that stoeres the top scoring activations for each filter
    
    for f in range(num_filters): #Iterate through filters and for each filter compute the activations of all the sequences
        filter_activations = activations[:, f, :] #For that filter compute the activation
        threshold = np.quantile(filter_activations, 1-top_fraction) #Get the top matches of that filter
        sample_indices, pos_indices = np.where(filter_activations >= threshold) #Get the sequence and the position that the best matches occure
        
        for sample_idx, pos_idx in zip(sample_indices, pos_indices):
            subseq = sequences[sample_idx, :, pos_idx:pos_idx+kernel_size] #Retrive the sequence
            if subseq.shape[1] == kernel_size: #Doublecheck that the retrive sequence is of the correct shape
                top_subseqs[f].append(subseq)
    
    return top_subseqs


def get_consensus(pwm):
    base_map = ['A', 'C', 'G', 'T']
    most_frequent = np.argmax(pwm, axis=0)
    consensus = ''.join([base_map[i] for i in most_frequent])
    return(consensus)


def onehot_to_pwm(subseq_list): #This function takes the one hot encoded sequences and returns a PWM
    """
    subseq_list: list of numpy arrays (4, kernel_size)
    Returns: PWM (DataFrame)
    """
    counts = np.sum(np.stack(subseq_list), axis=0)  # sum over sequences
    pwm = counts / counts.sum(axis=0)  # normalize columns
    return pwm



