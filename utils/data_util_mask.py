from itertools import count
from re import S
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import numpy as np
import pandas as pd
import random
import math
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem
from torch_geometric.data import Batch
from torch_geometric.data import Data
from utils.get_vocab import get_motifs, get_motifs_edges
from utils.loader import graph_data_obj_to_mol_simple
from utils.chemutils import brics_decomp, get_clique_mol
from collections import deque
import copy
from torch_geometric.utils import subgraph
from rdkit.Chem import MACCSkeys
import random
from rdkit import DataStructs
from rdkit.Chem import rdMolChemicalFeatures
from rdkit import RDConfig
import pickle
import networkx as nx
import copy




# allowable node and edge features
allowable_features = {
    'possible_atomic_num_list' : list(range(1, 119)) + ['misc'],
    'possible_chirality_list' : [
        'CHI_UNSPECIFIED',
        'CHI_TETRAHEDRAL_CW',
        'CHI_TETRAHEDRAL_CCW',
        'CHI_OTHER',
        'misc'
    ],
    'possible_degree_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 'misc'],
    'possible_formal_charge_list' : [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 'misc'],
    'possible_numH_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8, 'misc'],
    'possible_number_radical_e_list': [0, 1, 2, 3, 4, 'misc'],
    'possible_hybridization_list' : [
        'SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'misc'
        ],
    'possible_is_aromatic_list': [False, True, 'misc'],
    'possible_is_in_ring_list': [False, True, 'misc'],
    'possible_bond_type_list' : [
        'SINGLE',
        'DOUBLE',
        'TRIPLE',
        'AROMATIC',
        'misc'
    ],
    'possible_bond_stereo_list': [
        'STEREONONE',
        'STEREOZ',
        'STEREOE',
        'STEREOCIS',
        'STEREOTRANS',
        'STEREOANY',
        'misc'
    ], 
    'possible_is_conjugated_list': [False, True, 'misc'],
}

class DataLoaderMaskingPred(torch.utils.data.DataLoader):
    r"""Data loader which merges data objects from a
    :class:`torch_geometric.data.dataset` to a mini-batch.
    Args:
        dataset (Dataset): The dataset from which to load the data.
        batch_size (int, optional): How may samples per batch to load.
            (default: :obj:`1`)
        shuffle (bool, optional): If set to :obj:`True`, the data will be
            reshuffled at every epoch (default: :obj:`True`)
    """

    def __init__(self, predata_list, taska, taskb, taskc, taskd, dataset, smiles_list, batch_size=1, shuffle=True, motif_mask_rate=0.25, intermotif_mask_rate=1, masking_strategy='node', mask_edge=0.0, **kwargs):
        self.dramatic_mask = MaskAtom(taska, taskb, taskc, taskd, num_atom_type = 119, num_edge_type = 5, mask_rate = motif_mask_rate, inter_mask_rate = intermotif_mask_rate, mask_strat = masking_strategy, mask_edge=mask_edge)
        self.smiles_list = smiles_list
        self.taska = taska
        self.taskb = taskb
        self.taskc = taskc
        self.taskd = taskd
        self.predata_list = predata_list
        
        super(DataLoaderMaskingPred, self).__init__(
            dataset,
            batch_size,
            shuffle,
            collate_fn=self.collate_fn,
            **kwargs)
    
    def collate_fn(self, batches):
        batchs = [self.dramatic_mask(x, self.smiles_list[x.id], self.predata_list[x.id]) for x in batches]
        return BatchMasking.from_data_list(batchs, self.taska, self.taskd)


class BatchMasking(Data):
    r"""A plain old python object modeling a batch of graphs as one big
    (dicconnected) graph. With :class:`torch_geometric.data.Data` being the
    base class, all its methods can also be used here.
    In addition, single graphs can be reconstructed via the assignment vector
    :obj:`batch`, which maps each node to its respective graph identifier.
    """

    def __init__(self, batch=None, **kwargs):
        super(BatchMasking, self).__init__(**kwargs)
        self.batch = batch

    @staticmethod
    def from_data_list(data_list, taska, taskd):
        r"""Constructs a batch object from a python list holding
        :class:`torch_geometric.data.Data` objects.
        The assignment vector :obj:`batch` is created on the fly."""
        keys = [set(data.keys) for data in data_list]
        keys = list(set.union(*keys))
        assert 'batch' not in keys

        batch = BatchMasking()

        for key in keys:
            batch[key] = []
        batch.batch = []
        batch.batch_motif_view_node = []
        batch.batch_overlapped_context = []
        batch.overlapped_context_size = []
        batch.substruct = []
        batch.context = []
        cumsum_main = 0
        cumsum_substruct = 0
        cumsum_context = 0
        cumsum_node = 0
        cumsum_edge = 0
        cumsum_motif = 0
        cumsum_node_motif_view = 0
        for i, data in enumerate(data_list):
            num_nodes = data.num_nodes
            num_motif = data.num_ph[0][0]
            batch.batch.append(torch.full((num_nodes, ), i, dtype=torch.long))
            num_motif_view_nodes = data.node_num_motif_view[0][0]
            batch.batch_motif_view_node.append(torch.full((num_motif_view_nodes, ), i, dtype=torch.long))
                
            for key in data.keys:
                item = data[key]
                if key in ['edge_index', 'masked_atom_indices_atom', 'masked_motif_indices']:
                    item = item + cumsum_node
                if key in ['motif_chosen_idx']:
                    item = item + cumsum_motif
                if key in ['motif_hidden_idx']:
                    item = item + cumsum_node_motif_view
                batch[key].append(item)

            cumsum_node += num_nodes
            cumsum_edge += data.edge_index.shape[1]
            cumsum_motif += num_motif
            cumsum_node_motif_view += num_motif_view_nodes

        for key in keys:
            if key == 'motifs':
                continue
            batch[key] = torch.cat(
                batch[key], dim=data_list[0].__cat_dim__(key, batch[key][0]))
        
        # Records for pooling (original graph and motif view)
        batch.batch = torch.cat(batch.batch, dim=-1)
        batch.batch_motif_view_node = torch.cat(batch.batch_motif_view_node, dim=-1)
        
        return batch.contiguous()

    def cumsum(self, key, item):
        r"""If :obj:`True`, the attribute :obj:`key` with content :obj:`item`
        should be added up cumulatively before concatenated together.
        .. note::
            This method is for internal use only, and should only be overridden
            if the batch concatenation process is corrupted for a specific data
            attribute.
        """
        return key in ['edge_index', 'face', 'masked_atom_indices', 'connected_edge_indices']

    @property
    def num_graphs(self):
        """Returns the number of graphs in the batch."""
        return self.batch[-1].item() + 1

class MaskAtom:
    def __init__(self, taska, taskb, taskc, taskd, num_atom_type, num_edge_type, mask_rate, inter_mask_rate, mask_strat, mask_edge):
        """
        Randomly masks an atom, and optionally masks edges connecting to it.
        The mask atom type index is num_possible_atom_type
        The mask edge type index in num_possible_edge_type
        :param num_atom_type:
        :param num_edge_type:
        :param mask_rate: % of atoms/motifs to be masked
        :param inter_mask_rate: % of atoms within motif to be masked
        :param mask_strat: node or element-wise masking
        :param mask_edge: If True, also mask the edges that connect to the
        masked atoms
        """
        self.num_atom_type = num_atom_type
        self.num_edge_type = num_edge_type
        self.mask_rate = mask_rate
        self.mask_edge = mask_edge
        
        self.num_chirality_tag = 3
        self.num_bond_direction = 3 

        self.offset = 0

        self.inter_mask_rate = inter_mask_rate
        self.mask_strat = mask_strat
        
        self.taska = taska
        self.taskb = taskb
        self.taskc = taskc
        self.taskd = taskd
        

    def __call__(self, data, smiles, predata, masked_atom_indices=None):
        """
        :param data: pytorch geometric data object. Assume that the edge
        ordering is the default pytorch geometric ordering, where the two
        directions of a single edge occur in pairs.
        Eg. data.edge_index = tensor([[0, 1, 1, 2, 2, 3],
                                     [1, 0, 2, 1, 3, 2]])
        :param masked_atom_indices: If None, then randomly samples num_atoms
        * mask rate number of atom indices
        Otherwise a list of atom idx that sets the atoms to be masked (for
        debugging only)
        :return: None, Creates new attributes in original data object:
        data.mask_node_idx
        data.mask_node_label
        data.mask_edge_idx
        data.mask_edge_label
        """
        motifs = predata.motifs
        # print(motifs)
        num_atoms = data.x.size()[0]
        sample_size = int(num_atoms * self.mask_rate + 1)  
        data.num_ph = predata.num_ph
        mol = Chem.MolFromSmiles(smiles)
        data.molweight = torch.tensor(Descriptors.MolWt(mol)).repeat(1, 2)
        
        # atom view unmasked
        data.atom_view_unmasked_x = data.x.clone()
        data.atom_view_unmasked_edge_index = data.edge_index.clone()
        data.atom_view_unmasked_edge_attr = data.edge_attr.clone()
        # print("atom view unmask")
        if len(motifs) > 1: 
            masked_atom_indices_atom = []
            masked_motif_indices = []
            # Select motifs according to 
            while len(masked_atom_indices_atom) <= sample_size and len(masked_motif_indices) <= (len(motifs) - 1):
                motif_idx = random.sample(range(0, len(motifs)), 1)[0]
                if motif_idx not in masked_motif_indices:
                    masked_motif_indices.append(motif_idx)
                    candidate = motifs[motif_idx]
                    for index in candidate:
                        masked_atom_indices_atom.append(index)
                        
            data.masked_atom_indices_atom = torch.tensor(masked_atom_indices_atom)
            
            # print(data.masked_atom_indices_atom)
            
            # atom view masked
            data.atom_view_masked_x = data.x.clone()
            data.atom_view_masked_edge_index = data.edge_index.clone()
            data.atom_view_masked_edge_attr = data.edge_attr.clone()
            # Find the idx of the corresponding edge
            connected_edge_indices = []
            for bond_idx, (u, v) in enumerate(data.atom_view_masked_edge_index.cpu().numpy().T):
                for atom_idx in masked_atom_indices_atom:
                    if atom_idx in set((u, v)) and bond_idx not in connected_edge_indices:
                        connected_edge_indices.append(bond_idx)
            atoms_inter_edge_indices = torch.tensor(connected_edge_indices)
            
            data.atom_view_masked_x[masked_atom_indices_atom, 0] = len(allowable_features['possible_atomic_num_list']) - 1
            data.atom_view_masked_x[masked_atom_indices_atom, 1] = len(allowable_features['possible_chirality_list']) - 1
            data.atom_view_masked_x[masked_atom_indices_atom, 2] = len(allowable_features['possible_degree_list']) - 1
            data.atom_view_masked_x[masked_atom_indices_atom, 3] = len(allowable_features['possible_formal_charge_list']) - 1
            data.atom_view_masked_x[masked_atom_indices_atom, 4] = len(allowable_features['possible_numH_list']) - 1
            data.atom_view_masked_x[masked_atom_indices_atom, 5] = len(allowable_features['possible_number_radical_e_list']) - 1
            data.atom_view_masked_x[masked_atom_indices_atom, 6] = len(allowable_features['possible_hybridization_list']) - 1
            data.atom_view_masked_x[masked_atom_indices_atom, 7] = len(allowable_features['possible_is_aromatic_list']) - 1
            data.atom_view_masked_x[masked_atom_indices_atom, 8] = len(allowable_features['possible_is_in_ring_list']) - 1
            data.atom_view_masked_edge_attr[atoms_inter_edge_indices, 0] = len(allowable_features['possible_bond_type_list']) - 1
            data.atom_view_masked_edge_attr[atoms_inter_edge_indices, 1] = len(allowable_features['possible_bond_stereo_list']) - 1
            data.atom_view_masked_edge_attr[atoms_inter_edge_indices, 2] = len(allowable_features['possible_is_conjugated_list']) - 1
            
            # print("atom view masked")
            # motif view unmasked & motif view masked
            new_motif = []
            combine_motif_idx = []
            motif_view_idx = []
            # motif
            i = 0
            j = 0
            for motif in motifs:
                my_bool = random.choice([True, False])
                if i == 0 or i == 1:
                    my_bool = True
                if my_bool == True:
                    new_motif.append(motif)
                    combine_motif_idx.append(i)
                    motif_view_idx.append(j)
                    j = j + 1
                else:
                    for atom in motif:
                        new_motif.append([atom])
                        j = j + 1
                i = i + 1
                
            data.motif_chosen_idx = torch.tensor(combine_motif_idx)
            data.motif_hidden_idx = torch.tensor(motif_view_idx)
            data.node_num_motif_view = torch.tensor(len(new_motif)).repeat(2, 2) 
            data.motif_view_unmasked_x, data.motif_view_unmasked_edge_index, data.motif_view_unmasked_edge_attr = pool_motifs(data.atom_view_unmasked_x, data.atom_view_unmasked_edge_index, data.atom_view_unmasked_edge_attr, new_motif)
            # print(new_motif)
            # print("motif view unmask") 
            data.motif_view_masked_x, data.motif_view_masked_edge_index, data.motif_view_masked_edge_attr = pool_motifs(data.atom_view_masked_x, data.atom_view_masked_edge_index, data.atom_view_masked_edge_attr, new_motif)
            
            # mask edge
            masked_motifs_indices = get_motif_indices_of_atoms(masked_atom_indices_atom, new_motif)
            motif_connected_edge_indices = []
            for bond_idx, (u, v) in enumerate(data.motif_view_masked_edge_index.cpu().numpy().T):
                for motif_idx in masked_motifs_indices:
                    if motif_idx in set((u, v)) and bond_idx not in motif_connected_edge_indices:
                        motif_connected_edge_indices.append(bond_idx)
            motif_motifs_inter_edge_indices = torch.tensor(motif_connected_edge_indices)
            
            if motif_motifs_inter_edge_indices.size()[0] > 0:
                data.motif_view_masked_edge_attr[motif_motifs_inter_edge_indices, 0] = len(allowable_features['possible_bond_type_list']) - 1
                data.motif_view_masked_edge_attr[motif_motifs_inter_edge_indices, 1] = len(allowable_features['possible_bond_stereo_list']) - 1
                data.motif_view_masked_edge_attr[motif_motifs_inter_edge_indices, 2] = len(allowable_features['possible_is_conjugated_list']) - 1
            
            # print("motif view mask")

        else:
            # Only one molecule of motif, not masked
            data.node_num_motif_view = torch.tensor(data.x.size()[0]).repeat(2, 2) 
            
            data.atom_view_masked_x = data.x.clone()
            data.atom_view_masked_edge_index = data.edge_index.clone()
            data.atom_view_masked_edge_attr = data.edge_attr.clone()
            
            data.motif_view_unmasked_x = torch.cat((data.x, data.x), dim=1)
            data.motif_view_unmasked_edge_index = data.edge_index.clone()
            data.motif_view_unmasked_edge_attr = data.edge_attr.clone()
            
            data.motif_view_masked_x = torch.cat((data.x, data.x), dim=1)
            data.motif_view_masked_edge_index = data.edge_index.clone()
            data.motif_view_masked_edge_attr = data.edge_attr.clone()
        
        # Atomic prediction task
        if (self.taskb) and len(motifs) > 1:
            # node-wise masking
            # mask_atom_labels_list = []
            # for atom_idx in masked_atom_indices_atom:
            #     mask_atom_labels_list.append(data.x[atom_idx].view(1, -1))
            # data.mask_atom_label = torch.cat(mask_atom_labels_list, dim=0)
            # atom_type = F.one_hot(data.mask_atom_label[:, 0], num_classes=self.num_atom_type).float()
            data.masked_atom_indices_atom = torch.tensor(masked_atom_indices_atom)
            atom_type = F.one_hot(data.x[masked_atom_indices_atom, 0], num_classes=self.num_atom_type).float()
            data.node_attr_label = atom_type
        
        # MACCS fingerprint prediction task
        if self.taskc:
            data.maccs_key = predata.maccs_key.unsqueeze(0)
        
        # PFP fingerprint constractive learning task
        if self.taskd:
            data.phlist = predata.phlist
            data.graph_ph = predata.graph_ph.unsqueeze(0)
        
        return data

    def __repr__(self):
        return '{}(num_atom_type={}, num_edge_type={}, mask_rate={}, mask_edge={})'.format(
            self.__class__.__name__, self.num_atom_type, self.num_edge_type,
            self.mask_rate, self.mask_edge)

# x, edge_index, edge_attr = pool_motifs(x, edge_index, edge_attr, motifs)
def pool_motifs(x, edge_index, edge_attr, motifs):
    # Pooling of node features
    new_x = []
    for motif in motifs:
        # For each motif, the average of its internal node features is calculated
        if len(motif) > 1:
            x_float = x[motif, :].float()
            # 计算均值和总和
            mean_result = x_float.mean(dim=0)
            sum_result = x_float.sum(dim=0)
            # Cat the mean and sum results along the last dimension (dim=1).
            motif_x = torch.cat((mean_result, sum_result), dim=0)
        else:
            motif_x = torch.cat((x[motif, :].squeeze(0), x[motif, :].squeeze(0)), dim=0)
        new_x.append(motif_x)
    new_x = torch.stack(new_x)
    # new_x = new_x.long()
    
    # The edges are then processed, leaving only the edges that span motif
    motif_edges = []
    motif_edge_attrs = []
    motif_to_new_index = {node: i for i, motif in enumerate(motifs) for node in motif}
    
    for i, (source, target) in enumerate(edge_index.T):
        source_motif = motif_to_new_index.get(source.item(), -1)
        target_motif = motif_to_new_index.get(target.item(), -1)
        
        # If the source and destination nodes belong to different motif, we keep this edge
        if source_motif != -1 and target_motif != -1 and source_motif != target_motif:
            motif_edges.append([source_motif, target_motif])
            motif_edge_attrs.append(edge_attr[i])
    
    # Converts edges and edge properties to tensors
    new_edge_index = torch.tensor(motif_edges, dtype=torch.long).t()
    new_edge_attr = torch.stack(motif_edge_attrs) if len(motif_edge_attrs) > 0 else torch.tensor([])
    
    return new_x, new_edge_index, new_edge_attr

def get_motif_indices_of_atoms(masked_atom_indices_atom, motifs):
    """
   Given a set of atomic indexes and MOTIF definitions, returns a unique set of MOTIF numbers in which these atoms reside.

    Parameter:
        - masked_atom_indices_atom: A list of indexes of selected atoms.
        - Motifs: A list of all motifs in the diagram, each motif represented by a list of atomic indexes contained in it.

    Output:
        - motif_indices_tensor: A unique set of motif numbers where the selected atom is located.
    """
    motif_indices = set()  # Use collections to automate the handling of uniqueness

    # Iterate over all labeled atoms
    for atom in masked_atom_indices_atom:
        # Iterate through all motifs to find the motif that contains the current atom
        for motif_idx, motif in enumerate(motifs):
            if atom in motif:
                # Find the corresponding motif and record its number
                motif_indices.add(motif_idx)
                break  # If you assume that an atom belongs to only one motif, you can jump out of the inner loop

    motif_indices_list = list(motif_indices)

    motif_indices_tensor = torch.tensor(motif_indices_list)
    
    return motif_indices_tensor

def graph_data_obj_to_nx_simple(data):
    """
    Converts graph Data object required by the pytorch geometric package to
    network x data object. NB: Uses simplified atom and bond features,
    and represent as indices. NB: possible issues with recapitulating relative
    stereochemistry since the edges in the nx object are unordered.
    :param data: pytorch geometric Data object
    :return: network x object
    """
    G = nx.Graph()

    # atoms
    atom_features = data.x.cpu().numpy()
    num_atoms = atom_features.shape[0]
    for i in range(num_atoms):
        atomic_num_idx = atom_features[i][0]
        chirality_tag_idx = atom_features[i][1]
        G.add_node(i, atom_num_idx=atomic_num_idx, chirality_tag_idx=chirality_tag_idx)
        pass

    # bonds
    edge_index = data.edge_index.cpu().numpy()
    edge_attr = data.edge_attr.cpu().numpy()
    num_bonds = edge_index.shape[1]
    for j in range(0, num_bonds, 2):
        begin_idx = int(edge_index[0, j])
        end_idx = int(edge_index[1, j])
        bond_type_idx = edge_attr[j][0]
        bond_dir_idx = edge_attr[j][1]
        if not G.has_edge(begin_idx, end_idx):
            G.add_edge(begin_idx, end_idx, bond_type_idx=bond_type_idx,
                       bond_dir_idx=bond_dir_idx)

    return G

def reset_idxes(G):
    """
    Resets node indices such that they are numbered from 0 to num_nodes - 1
    :param G:
    :return: copy of G with relabelled node indices, mapping
    """
    mapping = {}
    for new_idx, old_idx in enumerate(G.nodes()):
        mapping[old_idx] = new_idx
    new_G = nx.relabel_nodes(G, mapping, copy=True)
    return new_G, mapping

def nx_to_graph_data_obj_simple(G):
    """
    Converts nx graph to pytorch geometric Data object. Assume node indices
    are numbered from 0 to num_nodes - 1. NB: Uses simplified atom and bond
    features, and represent as indices. NB: possible issues with
    recapitulating relative stereochemistry since the edges in the nx
    object are unordered.
    :param G: nx graph obj
    :return: pytorch geometric Data object
    """
    # atoms
    num_atom_features = 2  # atom type,  chirality tag
    atom_features_list = []
    for _, node in G.nodes(data=True):
        atom_feature = [node['atom_num_idx'], node['chirality_tag_idx']]
        atom_features_list.append(atom_feature)
    x = torch.tensor(np.array(atom_features_list), dtype=torch.long)

    # bonds
    num_bond_features = 2  # bond type, bond direction
    if len(G.edges()) > 0:  # mol has bonds
        edges_list = []
        edge_features_list = []
        for i, j, edge in G.edges(data=True):
            edge_feature = [edge['bond_type_idx'], edge['bond_dir_idx']]
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        # data.edge_index: Graph connectivity in COO format with shape [2, num_edges]
        edge_index = torch.tensor(np.array(edges_list).T, dtype=torch.long)

        # data.edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
        edge_attr = torch.tensor(np.array(edge_features_list),
                                 dtype=torch.long)
    else:   # mol has no bonds
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, num_bond_features), dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    return data


