import sys
import os
# Put the parent directory path into sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import torch
from torch_geometric.data import DataLoader
import torch.optim as optim
from model.model_deepergcn import DeeperGCN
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
from collections import OrderedDict
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from model.model_gin import GNN, GNN_graphpred
from model.model_deepergcn import DeeperGCN
from utils.splitters import scaffold_split
import torch.distributed as dist

# for AUC margin loss
from libauc.losses import AUCMLoss
from libauc.optimizers import PESG
import tensorflow as tf
import multiprocessing
from multiprocessing import Manager, Pool
from utils.loader import MoleculeDataset
from ogb.lsc import PygPCQM4Mv2Dataset

dataset_name = ["ogbg-molclintox", "ogbg-molbace", "ogbg-molbbbp", "ogbg-molsider", "ogbg-moltox21", "ogbg-moltoxcast", "ogbg-molhiv", "ogbg-molmuv","ogbg-molesol", "ogbg-molfreesolv", "ogbg-mollipo"]
for dn in dataset_name:
    dataset = PygGraphPropPredDataset(name=dn)
    
dataset = MoleculeDataset('dataset/' + "zinc", dataset="zinc")
dataset = MoleculeDataset('dataset/' + "qm7", dataset="qm7")
dataset = MoleculeDataset('dataset/' + "qm8", dataset="qm8")
dataset = MoleculeDataset('dataset/' + "qm9", dataset="qm9")