import sys
import os
# Put the parent directory path into sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
    
import torch
from torch_geometric.data import DataLoader
import torch.optim as optim
from model.model_deepergcn_mask import DeeperGCN
from tqdm import tqdm
import numpy as np
import pandas as pd
from utils.args import ArgsInit
from utils.ckpt_util import save_ckpt
import logging
import time, os
import statistics
from ogb.graphproppred import PygGraphPropPredDataset, Evaluator
import torch.nn.functional as F
from utils.logger import create_exp_dir
from utils.data_util_mask import *
from utils.loader import MoleculeDataset
import gzip
import torch.nn as nn
from functools import partial
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from rdkit import Chem, DataStructs
import torch.linalg as linalg
import sys
from torch.linalg import norm
import copy
from collections import OrderedDict
import math
from itertools import product
import matplotlib.pyplot as plt
from collections import Counter
from joblib import load
from utils.mol_encoder import AtomEncoder, BondEncoder
from model.model_gin_mask import GNN, GNN_graphpred
from model.model_deepergcn_mask import DeeperGCN

# for AUC margin loss
from libauc.losses import AUCMLoss
from libauc.optimizers import PESG
import tensorflow as tf

def set_all_seeds(SEED):
    """Lock all possible random number seeds"""
    torch.manual_seed(SEED)  
    torch.cuda.manual_seed(SEED)  
    torch.cuda.manual_seed_all(SEED)  
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False  
    
args = ArgsInit().save_exp()

def sce_loss(x, y, alpha=1):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)

    loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)
    loss = loss.mean()
    return loss

def js_div(p_output,q_output, get_softmax=True):
    """
    Function that measures JS divergence between target and output logits:
    """
    KLDivLoss = nn.KLDivLoss(reduction='batchmean')
    
    if get_softmax:
        p_output = F.softmax(p_output, dim=1)
        q_output = F.softmax(q_output, dim=1)
        
    # log_mean_output = ((p_output + q_output)/2).log()
    log_mean_output = torch.clamp((p_output + q_output)/2, min=1e-8, max=1.0).log()    
    
    return (KLDivLoss(log_mean_output, p_output) + KLDivLoss(log_mean_output, q_output))/2

def cos_sim(hiddens_a, hiddens_b):
    """
    Calculate the cosine similarity between the two batch hiddens.
    
    Parameter:
        - hiddens_a: The first batch of hidden representations, in the shape of (batch_size, hidden_size)
        - hiddens_b: The hidden representations of the second batch, the same shape as the hiddens_a
        
    Return:
        - cosine_similarity: The mean of the cosine similarity between all hidden pairs
    """
    # Calculate the dot product
    dot_product = torch.sum(hiddens_a * hiddens_b, dim=1)
    # Calculate the L2 norm for two batch hiddens
    norm_a = torch.norm(hiddens_a, p=2, dim=1)
    norm_b = torch.norm(hiddens_b, p=2, dim=1)
    # Calculate cosine similarity
    cosine_similarity = dot_product / (norm_a * norm_b)
    
    return torch.mean(cosine_similarity)

def cos_sim_vector(hiddens_a, hiddens_b):
    """
    Calculate the cosine similarity between the two batch hiddens.
    
    Parameter:
        - hiddens_a: The first batch of hidden representations, in the shape of (batch_size, hidden_size)
        - hiddens_b: The hidden representations of the second batch, the same shape as the hiddens_a
        
    Return:
        - cosine_similarity: A list of cosine similarities between all hidden pairs
    """
    dot_product = torch.sum(hiddens_a * hiddens_b, dim=1)
    norm_a = torch.norm(hiddens_a, p=2, dim=1)
    norm_b = torch.norm(hiddens_b, p=2, dim=1)
    cosine_similarity = dot_product / (norm_a * norm_b)
    
    return cosine_similarity

def pool_func(x, batch, mode = "sum"):
    if mode == "sum":
        return global_add_pool(x, batch)
    elif mode == "mean":
        return global_mean_pool(x, batch)
    elif mode == "max":
        return global_max_pool(x, batch)

def cycle_index(num, shift):
    arr = torch.arange(num) + shift
    arr[-shift:] = torch.arange(shift)
    return arr

def map_values_to_indices(tensor_list):
    # Create a dictionary that stores the mapping of each unique value to the index list
    value_to_indices = {i: [] for i in range(32)} 
    
    # Traverse the tensor list to update the mapping
    for index, tensor in enumerate(tensor_list):
        value = tensor.item() 
        if value <= 31 and value >= 0:
            # Add an index under the corresponding value
            value_to_indices[value].append(index)
    
    # Remove keys that are not mapped to any index
    value_to_indices = {k: v for k, v in value_to_indices.items() if v}
    
    return value_to_indices

def align_tensors_by_repeating(tensor_a, tensor_b):
    len_a = tensor_a.size(0)
    len_b = tensor_b.size(0)

    longer_len = max(len_a, len_b)

    # If the lengths are different, repeat the shorter tensor to match the longer tensor length
    if len_a < longer_len:
        repeat_times = longer_len // len_a
        if longer_len % len_a != 0:
            repeat_times += 1
        tensor_a = tensor_a.repeat(repeat_times, 1)
        tensor_a = tensor_a[:longer_len]

    if len_b < longer_len:
        repeat_times = longer_len // len_b
        if longer_len % len_b != 0:
            repeat_times += 1
        tensor_b = tensor_b.repeat(repeat_times, 1)
        tensor_b = tensor_b[:longer_len]

    return tensor_a, tensor_b

def compute_motif_fingerprints(phlist, num_bits):
    # num_bits is how many bits the flag needs to represent the largest fingerprint
    # Create a list to save the results of each motif by bit or bit
    motif_fingerprints = []
    for fingerprint in phlist:
        motif_fingerprint = torch.zeros(num_bits, dtype=torch.int)
        # Convert the decimal fingerprint to a binary vector
        binary_fp = torch.tensor([int(i) for i in f'{fingerprint.item():0{num_bits}b}'], dtype=torch.int)
        # Bitwise or arithmetic, update motif_fingerprint
        motif_fingerprint |= binary_fp
        motif_fingerprints.append(motif_fingerprint)
    return torch.stack(motif_fingerprints)

def compute_graph_fingerprints(phlist, num_bits):
    fingerprints = []
    for fingerprint in phlist:
        graph_fingerprint = torch.zeros(num_bits, dtype=torch.int)
        binary_fp = torch.tensor([int(i) for i in f'{fingerprint.item():0{num_bits}b}'], dtype=torch.int)
        graph_fingerprint |= binary_fp
        fingerprints.append(graph_fingerprint)
    return torch.stack(fingerprints)

def binary_tensors_to_decimal_scalar_list(binary_tensors):
    decimal_list = []
    for tensor in binary_tensors:
        # Convert the binary Tensor to the corresponding string and further calculate its decimal value
        binary_str = ''.join(map(str, tensor.tolist()))
        decimal_number = int(binary_str, 2)
        # Encapsulate the decimal values as a tensor and add them to the list
        decimal_list.append(torch.tensor(decimal_number))
    return torch.stack(decimal_list)

def calculate_loss(d, e, d_shifted, e_shifted):
    ratios = d / (e + 1e-8)
    ratios_shifted = d_shifted / (e_shifted + 1e-8)
    
    # Calculate the loss value. All the pairs here are unique
    loss = ((ratios - ratios_shifted) ** 2).sum()
    
    return loss

def train(taska, taskb, taskc, taskd, atom_view, unmasked_motif_view, masked_motif_view, model_list, device, loader, optimizer_list):
    loss_list = []
    taska_loss = []
    taskb_loss = []
    taskc_loss = []
    taskd_loss = []
    
    atom_encoder, motif_encoder, encoder_model, atom_pred_decoder_model, model_context, MACCS_decoder_model, fp_decoder_model, graph_model = model_list
    optimizer_atom_encoder, optimizer_motif_encoder, optimizer_encoder, optimizer_dec_pred_atoms, optimizer_context, optimizer_dec_maccs,  optimizer_dec_fp,  optimizer_graph_model = optimizer_list
    
    atom_encoder.train()
    motif_encoder.train()
    encoder_model.train()
    if taska:
        graph_model.train()
    if taskb:
        atom_pred_decoder_model.train()
    if taskc:
        MACCS_decoder_model.train()
    if taskd:
        fp_decoder_model.train()

    criterion = nn.CrossEntropyLoss()
    criterion2 = nn.BCEWithLogitsLoss()
    
    for step, batch in enumerate(loader) :
        # start_time = time.time()
        # check_time = time.time()
        full_loss = 0
        batch = batch.to(device)
        # atom unmask
        h_atom_view_unmasked = atom_encoder(batch.atom_view_unmasked_x)
        node_atom_view_unmasked = encoder_model(batch.batch, h_atom_view_unmasked, batch.atom_view_unmasked_edge_index, batch.atom_view_unmasked_edge_attr)
        graph_atom_view_unmasked = pool_func(node_atom_view_unmasked, batch.batch, "mean")
        # atom mask
        h_atom_view_masked = atom_encoder(batch.atom_view_masked_x)
        node_atom_view_masked = encoder_model(batch.batch, h_atom_view_masked, batch.atom_view_masked_edge_index, batch.atom_view_masked_edge_attr)
        graph_atom_view_masked = pool_func(node_atom_view_masked, batch.batch, "mean")
        
        # motif unmask
        # Create a tensor of the same shape as batch.motif_view_unmasked_x for the results store
        h_motif_view_unmasked = torch.zeros(batch.motif_view_unmasked_x.size(0), h_atom_view_masked.size(1)).to(device)
        # Update the result tensor with advanced indexes and masks
        # Masks are generated, marked as True for atoms that need to be processed with motif_encoder
        mask = torch.zeros(batch.motif_view_unmasked_x.size(0), dtype=torch.bool).to(device)
        mask[batch.motif_hidden_idx] = True
        # print(mask)
        # print(batch.motif_view_unmasked_x)
        # For those atoms that need to be processed with motif_encoder, choose from h_motif_encoded
        h_motif_view_unmasked[mask] = motif_encoder(batch.motif_view_unmasked_x[mask])
        # For the other atoms, choose from h_atom_encoded
        h_motif_view_unmasked[~mask] = atom_encoder(batch.motif_view_unmasked_x[~mask, 0:9].long())
        node_motif_view_unmasked = encoder_model(batch.batch_motif_view_node, h_motif_view_unmasked, batch.motif_view_unmasked_edge_index, batch.motif_view_unmasked_edge_attr)
        graph_motif_view_unmasked = pool_func(node_motif_view_unmasked, batch.batch_motif_view_node, "mean")
        
        # motif mask
        h_motif_view_masked = torch.zeros(batch.motif_view_masked_x.size(0), h_atom_view_masked.size(1)).to(device)
        h_motif_view_masked[mask] = motif_encoder(batch.motif_view_masked_x[mask])
        h_motif_view_masked[~mask] = atom_encoder(batch.motif_view_masked_x[~mask, 0:9].long())
        node_motif_view_masked = encoder_model(batch.batch_motif_view_node, h_motif_view_masked, batch.motif_view_masked_edge_index, batch.motif_view_masked_edge_attr)
        graph_motif_view_masked = pool_func(node_motif_view_masked, batch.batch_motif_view_node, "mean")
        
        if taska:
            h_atom_unmasked_graph = graph_atom_view_unmasked
            h_atom_masked_graph = graph_atom_view_masked
            h_motif_unmasked_graph = graph_motif_view_unmasked
            h_motif_masked_graph = graph_motif_view_masked
            
            batch_size = len(h_atom_unmasked_graph)
            
            loss_1 = 0
            # Calculate the distance of the positive sample pair
            if atom_view:
                pos_sim_1 = torch.sum(h_atom_unmasked_graph * h_atom_masked_graph, dim = 1)
                loss_1 = loss_1 + criterion2(pos_sim_1.double(), torch.ones(len(pos_sim_1)).to(pos_sim_1).double())
            
            if masked_motif_view and unmasked_motif_view:
                pos_sim_2 = torch.sum(h_motif_unmasked_graph * h_motif_masked_graph, dim = 1)
                loss_1 = loss_1 + criterion2(pos_sim_2.double(), torch.ones(len(pos_sim_2)).to(pos_sim_2).double())    
            
            if atom_view and masked_motif_view:
                pos_sim_3 = torch.sum(h_atom_unmasked_graph * h_motif_masked_graph, dim = 1)
                loss_1 = loss_1 + criterion2(pos_sim_3.double(), torch.ones(len(pos_sim_3)).to(pos_sim_3).double())
            
            if atom_view and unmasked_motif_view:
                pos_sim_4 = torch.sum(h_motif_unmasked_graph * h_atom_masked_graph, dim = 1)
                loss_1 = loss_1 + criterion2(pos_sim_4.double(), torch.ones(len(pos_sim_4)).to(pos_sim_4).double())
            
            if atom_view and unmasked_motif_view:
                pos_sim_5 = torch.sum(h_atom_unmasked_graph * h_motif_unmasked_graph, dim = 1)
                loss_1 = loss_1 + criterion2(pos_sim_5.double(), torch.ones(len(pos_sim_5)).to(pos_sim_5).double())
            
            if atom_view and masked_motif_view:
                pos_sim_6 = torch.sum(h_atom_masked_graph * h_motif_masked_graph, dim = 1)
                loss_1 = loss_1 + criterion2(pos_sim_6.double(), torch.ones(len(pos_sim_6)).to(pos_sim_6).double())
            
            # Calculate the distance of the negative sample pair
            loss_0 = 0
            # Shifting
            roll_size = random.randint(1, batch_size - 1)  
            shift_order = list(range(batch_size - roll_size, batch_size)) + list(range(batch_size - roll_size))

            # atom_unmasked
            # Use this list of indexes to reorder the original tensors
            if atom_view:
                shifted_h_atom_unmasked_graph = h_atom_unmasked_graph[shift_order]
                neg_sim_1 = torch.sum(shifted_h_atom_unmasked_graph * h_atom_unmasked_graph, dim = 1)
                loss_0 = loss_0 + criterion2(neg_sim_1.double(), torch.zeros(len(neg_sim_1)).to(neg_sim_1).double())
            
            # atom_masked
            if atom_view:
                shifted_h_atom_masked_graph = h_atom_masked_graph[shift_order]
                neg_sim_2 = torch.sum(shifted_h_atom_masked_graph * h_atom_masked_graph, dim = 1)
                loss_0 = loss_0 + criterion2(neg_sim_2.double(), torch.zeros(len(neg_sim_2)).to(neg_sim_2).double())
                
            # motif_unmasked
            if unmasked_motif_view:
                shifted_h_motif_unmasked_graph = h_motif_unmasked_graph[shift_order]
                neg_sim_3 = torch.sum(shifted_h_motif_unmasked_graph * h_motif_unmasked_graph, dim = 1)
                loss_0 = loss_0 + criterion2(neg_sim_3.double(), torch.zeros(len(neg_sim_3)).to(neg_sim_3).double())
            
            # motif_masked
            if masked_motif_view:
                shifted_h_motif_masked_graph = h_motif_masked_graph[shift_order]
                neg_sim_4 = torch.sum(shifted_h_motif_masked_graph * h_motif_masked_graph, dim = 1)
                loss_0 = loss_0 + criterion2(neg_sim_4.double(), torch.zeros(len(neg_sim_4)).to(neg_sim_4).double())
            
            loss_all = loss_0 + loss_1
            full_loss = full_loss + loss_all*1.2
            taska_loss.append(loss_all.item()*1.2)
        else:
            taska_loss.append(0.0)
        
        if taskb and atom_view:
            # print("Encode time: ", time.time() - check_time)
            # check_time = time.time()
            pred_atom = atom_pred_decoder_model(node_atom_view_masked)
            # print("Decode time: ", time.time() - check_time)
            # check_time = time.time()

            masked_node_indices_atom = batch.masked_atom_indices_atom
            label_atom = batch.node_attr_label

            node_loss_type = criterion(pred_atom.double()[masked_node_indices_atom], torch.Tensor.double(label_atom))            
            full_loss = full_loss + node_loss_type*8.5
            taskb_loss.append(node_loss_type.item()*8.5)
            # check_time = time.time()
        else:
            taskb_loss.append(0.0)
        
        if taskc:
            pred_MACCS_atom = MACCS_decoder_model(graph_atom_view_masked)
            pred_MACCS_motif = MACCS_decoder_model(graph_motif_view_masked)
            # print("pred size:", pred.size())  # 预测的维度
            # print("target size:", batch.maccs_key.size())  # 目标的维度
            fploss = 0
            if atom_view:
                fploss = fploss + criterion2(pred_MACCS_atom.view(-1).double(), batch.maccs_key.view(-1).double())*4
            
            if masked_motif_view:
                fploss = fploss + criterion2(pred_MACCS_motif.view(-1).double(), batch.maccs_key.view(-1).double())*4
                
            full_loss = full_loss + fploss*2.5
            taskc_loss.append(fploss.item()*2.5)
        else:
            taskc_loss.append(0.0)
        
        if taskd:        
            h_graph = graph_atom_view_unmasked
            h_motif = node_motif_view_unmasked[batch.motif_hidden_idx]
            # Get the predictions
            fp_pred = fp_decoder_model(graph_atom_view_masked)
            fp_pred_motif = fp_decoder_model(node_motif_view_masked[batch.motif_hidden_idx])
            
            if unmasked_motif_view:
                value_to_indice = map_values_to_indices(batch.phlist[batch.motif_chosen_idx])
                slice_list = []
                
                # Get the corresponding list, the 0th list is the others, and the other list is specific classes
                for i in range(32):
                    indice = value_to_indice.get(i, [])
                    if len(indice) == 0:
                        continue
                    else:
                        slice_list.append(indice)
                
                # Calculate the numerator of a fraction
                pos_sim = 0
                indice_idx = 0
                for indice in slice_list:
                    class_size = len(indice)
                    #做滚动操作
                    if class_size > 1 and indice_idx >= 1:
                        roll_size = random.randint(1, class_size - 1)  # 包括头和尾
                        shift_order = list(range(class_size - roll_size, class_size)) + list(range(class_size - roll_size))
                        A_class = h_motif[indice]
                        A_shift = A_class[shift_order]
                        pos_sim = pos_sim + cos_sim(A_class, A_shift).exp()
                        indice_idx = indice_idx + 1
                    else:
                        indice_idx = indice_idx + 1
                        continue
                    
                # Calculate the denominator
                neg_sim = 0
                
                for i in range(len(slice_list)):
                    indice_a = slice_list[i]
                    a = h_motif[indice_a]
                    for j in range(i+1, len(slice_list)):
                        indice_b = slice_list[j]
                        b = h_motif[indice_b]
                        A_align, B_align = align_tensors_by_repeating(a,b)
                        neg_sim = neg_sim + cos_sim(A_align, B_align).exp()
                        
                motif_compare_loss = -(pos_sim/neg_sim).log()
            else:
                motif_compare_loss = 0
            
            # Predict the Motif fingerprint
            if masked_motif_view:
                motif_phlist = compute_motif_fingerprints(batch.phlist[batch.motif_chosen_idx], 5).to(device)
                motif_pred_loss = criterion2(fp_pred_motif.view(-1).float(), motif_phlist.view(-1).float())
            else:
                motif_pred_loss = 0
            
            # Calculate the fingerprints of the graph (the union of the motif fingerprints) and make predictions
            if atom_view:
                graph_ph = compute_graph_fingerprints(batch.graph_ph, 5).to(device)
                # print(fp_pred)
                # print(graph_ph)
                graph_pred_loss = criterion2(fp_pred.view(-1).float(), graph_ph.view(-1).float())
            else:
                graph_pred_loss = 0
            
            # Graph-level comparative learning
            if atom_view:
                value_to_indice_graph = map_values_to_indices(batch.graph_ph)
                slice_list_graph = []
                
                # Get the corresponding list, the 0th list is others, and the other lists are specific classes
                for i in range(32):
                    indice = value_to_indice_graph.get(i, [])
                    if len(indice) == 0:
                        continue
                    else:
                        slice_list_graph.append(indice)
                
                # Calculate the numerator of a fraction
                pos_sim_graph = 0
                
                indice_idx_graph = 0
                
                for indice in slice_list_graph:
                    class_size = len(indice)
                    # Shifting
                    if class_size > 1 and indice_idx_graph >= 1:
                        roll_size = random.randint(1, class_size - 1)  # 包括头和尾
                        shift_order = list(range(class_size - roll_size, class_size)) + list(range(class_size - roll_size))
                        A_class = h_graph[indice]
                        A_shift = A_class[shift_order]
                        pos_sim_graph = pos_sim_graph + cos_sim(A_class, A_shift).exp()
                        indice_idx_graph = indice_idx_graph + 1
                    else:
                        indice_idx_graph = indice_idx_graph + 1
                        continue
                    
                # Calculate the denominator
                neg_sim_graph = 0
                
                for i in range(len(slice_list_graph)):
                    indice_a = slice_list_graph[i]
                    a = h_graph[indice_a]
                    for j in range(i+1, len(slice_list_graph)):
                        indice_b = slice_list_graph[j]
                        b = h_graph[indice_b]
                        A_align, B_align = align_tensors_by_repeating(a,b)
                        neg_sim_graph = neg_sim_graph + cos_sim(A_align, B_align).exp()
                        
                graph_compare_loss = -(pos_sim_graph/neg_sim_graph).log()
            else:
                graph_compare_loss = 0
            
            full_loss = full_loss + (graph_pred_loss + motif_compare_loss + graph_compare_loss + motif_pred_loss)*1.5
            taskd_loss.append((graph_pred_loss + motif_compare_loss + graph_compare_loss + motif_pred_loss).item()*1.5)
        else:
            taskd_loss.append(0.0)
        
        optimizer_atom_encoder.zero_grad()
        optimizer_motif_encoder.zero_grad()
        optimizer_encoder.zero_grad()
        if taska:
            optimizer_graph_model.zero_grad()
        if taskb:
            optimizer_dec_pred_atoms.zero_grad()
        if taskc:
            optimizer_dec_maccs.zero_grad()
        if taskd:
            optimizer_dec_fp.zero_grad()
        full_loss.backward()
        if taska:
            optimizer_graph_model.step()
        if taskb:
            optimizer_dec_pred_atoms.step()
        if taskc:
            optimizer_dec_maccs.step()
        if taskd:
            optimizer_dec_fp.step()
        
        optimizer_encoder.step()
        optimizer_motif_encoder.step()
        optimizer_atom_encoder.step()
        loss_list.append(full_loss.item())
        # print("BP & OP time: ", time.time() - check_time)
        # logging.info(" Step:%s, loss:%.4f, time:%.4f"%(step + 1, full_loss, time.time()-start_time))
    
    loss_list_array = np.array(loss_list)
    loss_list_mean = np.mean(loss_list_array)
    
    taska_loss_array = np.array(taska_loss)
    taska_loss_mean = np.mean(taska_loss_array)
    
    taskb_loss_array = np.array(taskb_loss)
    taskb_loss_mean = np.mean(taskb_loss_array)
    
    taskc_loss_array = np.array(taskc_loss)
    taskc_loss_mean = np.mean(taskc_loss_array)
    
    taskd_loss_array = np.array(taskd_loss)
    taskd_loss_mean = np.mean(taskd_loss_array)
        
    return loss_list_mean, taska_loss_mean, taskb_loss_mean, taskc_loss_mean, taskd_loss_mean
    
    
def load_matching_parameters(model, trained_stat_dict):
    new_stat_dict = OrderedDict()
    for param_tensor in model.state_dict():
        if param_tensor in trained_stat_dict:
            if trained_stat_dict[param_tensor].shape == model.state_dict()[param_tensor].shape:
                new_stat_dict[param_tensor] = trained_stat_dict[param_tensor]
            else:
                print(f'Skip loading of {param_tensor} due to size mismatch.')
        else:
            print(f'{param_tensor} not found in the saved state_dict.')
    model.load_state_dict(new_stat_dict, strict=False)

def main():
    if args.use_gpu:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    else:
        device = torch.device('cpu')

    sub_dir = 'BS_{}-NF_{}'.format(args.batch_size, args.feature)
    set_all_seeds(args.random_seed)
    dataset = MoleculeDataset('dataset/' + args.dataset, dataset=args.dataset)
    
    # Small sample test
    if (args.small_test):
        dataset = torch.utils.data.Subset(dataset, indices=range(2))
    
    NUM_NODE_ATTR = 119
    MACCS_BITS = 167
    smiles_list = pd.read_csv('dataset/' + args.dataset + '/processed/smiles.csv', header=None)[0].tolist()
    args.num_node_features = NUM_NODE_ATTR
    #set up models, one for pre-training and one for context embeddings
    set_all_seeds(args.random_seed)
    taska = args.taska
    taskb = args.taskb
    taskc = args.taskc
    taskd = args.taskd
    atom_view = args.atom_view
    unmasked_motif_view = args.unmasked_motif_view
    masked_motif_view = args.masked_motif_view
    
    # zinc 250k
    with open('saved_models/predata_list_zinc.pkl', 'rb') as file:
        predata_list = pickle.load(file)
    
    loader = DataLoaderMaskingPred(predata_list, taska, taskb, taskc, taskd, dataset, smiles_list, batch_size=args.batch_size, 
                                    shuffle=True, num_workers = 0, motif_mask_rate=args.motif_to_mask_percent, 
                                    intermotif_mask_rate=args.node_to_mask_percent, masking_strategy=args.mask_strat, 
                                    mask_edge=0)
        
    set_all_seeds(args.random_seed)
    
    atom_encoder = AtomEncoder(emb_dim=args.hidden_channels).to(device)
    motif_encoder = torch.nn.Linear(18, args.hidden_channels).to(device)
    # encoder_model = DeeperGCN(args).to(device)
    encoder_model = GNN_graphpred(args.num_layers, args.hidden_channels, JK = "last", drop_ratio = args.dropout).to(device)
    atom_pred_decoder_model = torch.nn.Linear(args.hidden_channels, NUM_NODE_ATTR).to(device)
    model_context = copy.deepcopy(encoder_model)
    MACCS_decoder_model = torch.nn.Linear(args.hidden_channels, MACCS_BITS).to(device)
    fp_decoder_model = torch.nn.Linear(args.hidden_channels, 5).to(device)
    graph_decoder_model = torch.nn.Linear(args.hidden_channels, 64).to(device)
    
    model_list = [atom_encoder, motif_encoder, encoder_model, atom_pred_decoder_model, model_context, MACCS_decoder_model, fp_decoder_model, graph_decoder_model]
    
    optimizer_atom_encoder = optim.Adam(atom_encoder.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_motif_encoder = optim.Adam(motif_encoder.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_encoder = optim.Adam(encoder_model.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_dec_pred_atoms = optim.Adam(atom_pred_decoder_model.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_context = optim.Adam(model_context.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_dec_maccs = optim.Adam(MACCS_decoder_model.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_dec_fp = optim.Adam(fp_decoder_model.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_graph = optim.Adam(graph_decoder_model.parameters(), lr=args.lr, weight_decay=args.decay)
    
    optimizer_list = [optimizer_atom_encoder, optimizer_motif_encoder, optimizer_encoder, optimizer_dec_pred_atoms, optimizer_context, optimizer_dec_maccs, optimizer_dec_fp, optimizer_graph]

    # save 
    datetime_now = '2025-04-03'
    pretrained_prefix = 'pre_' if args.pretrained else ''
    virtual_node_prefilx = '-vt' if args.add_virtual_node else ''
    args.configs = '[%s]Train_%s_im_%.4f_rd_%s_%s%s_%s_%s_wd_%s_lr_%s_B_%s_E_%s_%s_%s_g_%s_m_%s'%(datetime_now, args.dataset, args.imratio,  args.random_seed, pretrained_prefix, args.model_name, virtual_node_prefilx, args.activations, args.weight_decay, args.lr, args.batch_size, args.epochs,  args.loss, args.optimizer, args.gamma, args.margin)
    logging.info(args.save)  
    logging.info(args.configs)      

    start_time = time.time()
    start_time_local = time.time()
    
    writer = tf.summary.create_file_writer(args.save_dir)
    
    smallest_loss = 99999
    
    for epoch in range(1, args.epochs + 1):        
        epoch_loss, taska_loss, taskb_loss, taskc_loss, taskd_loss = train(taska, taskb, taskc, taskd, atom_view, unmasked_motif_view, masked_motif_view, model_list, device, loader, optimizer_list)
        string = 'Task'
        string_result = ''
        if taska:
            string = string + '_A'
            string_result = string_result + 'TaskA_loss:%4f, '%(taska_loss)
        if taskb:
            string = string + '_B'
            string_result = string_result + 'TaskB_loss:%4f, '%(taskb_loss)
        if taskc:
            string = string + '_C'
            string_result = string_result + 'TaskC_loss:%4f, '%(taskc_loss)
        if taskd:
            string = string + '_D'
            string_result = string_result + 'TaskD_loss:%4f, '%(taskd_loss)
        
        logging.info(string+", Epoch:%s, loss:%.4f, "%(epoch, epoch_loss) + string_result + "time:%.4f"%(time.time()-start_time_local))
        epoch_loss_scalar = epoch_loss.item()
        with writer.as_default():
            tf.summary.scalar('loss', epoch_loss_scalar, step=epoch)
            tf.summary.scalar('time', time.time()-start_time_local, step=epoch)
            if taska:
                tf.summary.scalar('taska_loss', taska_loss.item(), step=epoch)
            if taskb:
                tf.summary.scalar('taskb_loss', taskb_loss.item(), step=epoch)
            if taskc:
                tf.summary.scalar('taskc_loss', taskc_loss.item(), step=epoch)
            if taskd:
                tf.summary.scalar('taskd_loss', taskd_loss.item(), step=epoch)
            writer.flush()
        start_time_local = time.time()
        
        if epoch_loss.item() < smallest_loss or epoch == args.epochs:
            save_ckpt(encoder_model, optimizer_encoder,
                    round(epoch_loss.item(), 4), epoch,
                    args.model_save_path,
                    sub_dir, name_post = string+'_loss_smaller_E_%s_R%s'%(epoch, args.random_seed))
            smallest_loss = epoch_loss.item()
    
    end_time = time.time()
    total_time = end_time - start_time
    with writer.as_default():
        tf.summary.scalar('smallest loss', smallest_loss, step=args.epochs)
        tf.summary.scalar('total time', total_time, step=args.epochs)  
        writer.flush()
        
    logging.info('Total time: {}'.format(time.strftime('%H:%M:%S', time.gmtime(total_time))))
    writer.close()


if __name__ == "__main__":
    main()
