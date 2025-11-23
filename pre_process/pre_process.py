from operator import index
import os
import torch
import pickle
import collections
import math
import pandas as pd
import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem
from rdkit import DataStructs
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
from torch.utils import data
from torch_geometric.data import Data
from torch_geometric.data import InMemoryDataset
from torch_geometric.data import Batch
from itertools import repeat, product, chain
from utils.get_vocab import get_motifs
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
from utils.chemutils import brics_decomp, get_clique_mol, brics_decomp_ours
from collections import deque
import copy
from torch_geometric.utils import subgraph
from rdkit.Chem import MACCSkeys
import random
from rdkit import DataStructs
from rdkit.Chem import rdMolChemicalFeatures
from rdkit import RDConfig
import pickle
from joblib import dump

# allowable node and edge features
# allowable multiple choice node and edge features 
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

def safe_index(l, e):
    """
    Return index of element e in list l. If e is not present, return the last index
    """
    try:
        return l.index(e)
    except:
        return len(l) - 1


def mol_to_graph_data_obj_simple(mol):
    """
    Converts rdkit mol object to graph Data object required by the pytorch
    geometric package. NB: Uses simplified atom and bond features, and represent
    as indices
    :param mol: rdkit mol object
    :return: graph data object with the attributes: x, edge_index, edge_attr
    """
    # atoms

    # index = []

    atom_features_list = []
    for atom in mol.GetAtoms():
        # index.append(atom.GetIdx())
        atom_feature = [
            safe_index(allowable_features['possible_atomic_num_list'], atom.GetAtomicNum()),
            safe_index(allowable_features['possible_chirality_list'], str(atom.GetChiralTag())),
            safe_index(allowable_features['possible_degree_list'], atom.GetTotalDegree()),
            safe_index(allowable_features['possible_formal_charge_list'], atom.GetFormalCharge()),
            safe_index(allowable_features['possible_numH_list'], atom.GetTotalNumHs()),
            safe_index(allowable_features['possible_number_radical_e_list'], atom.GetNumRadicalElectrons()),
            safe_index(allowable_features['possible_hybridization_list'], str(atom.GetHybridization())),
            allowable_features['possible_is_aromatic_list'].index(atom.GetIsAromatic()),
            allowable_features['possible_is_in_ring_list'].index(atom.IsInRing()),
            ]
        atom_features_list.append(atom_feature)
    x = torch.tensor(np.array(atom_features_list), dtype=torch.long)

    # bonds
    num_bond_features = 3  # bond type, bond direction
    if len(mol.GetBonds()) > 0:  # mol has bonds
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_feature = [
                safe_index(allowable_features['possible_bond_type_list'], str(bond.GetBondType())),
                allowable_features['possible_bond_stereo_list'].index(str(bond.GetStereo())),
                allowable_features['possible_is_conjugated_list'].index(bond.GetIsConjugated()),
            ]
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        # data.edge_index: Graph connectivity in COO format with shape [2, num_edges]
        edge_index = torch.tensor(np.array(edges_list).T, dtype=torch.long)

        # data.edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
        edge_attr = torch.tensor(np.array(edge_features_list),
                                 dtype=torch.long)
    else:  # mol has no bonds
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, num_bond_features), dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    return data

def inter_motif_proximity(target_motif, neighbors, checked):
    queue = deque([(atom, 0) for atom in neighbors])  # Initialize queue with neighbors and distance
    
    while queue:
        current_atom, distance = queue.popleft()
        if current_atom.GetIdx() not in checked:
            checked.append(current_atom.GetIdx())
            for nei in current_atom.GetNeighbors():
                if nei.GetIdx() not in target_motif:
                    return distance + 1
                if nei.GetIdx() not in checked:
                    queue.append((nei, distance + 1))

    return 0  # If no outside atom found, return 0 or some value indicating target_motif is isolated

# x, edge_index, edge_attr = pool_motifs(x, edge_index, edge_attr, motifs)
def pool_motifs(x, edge_index, edge_attr, motifs):
    # Pooling of node features
    new_x = []
    for motif in motifs:
        # For each motif, the average of its internal node features is calculated
        motif_x = x[motif, :].float().mean(dim=0)  # Convert the relevant parts to a floating-point type before averaging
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
                break  

    motif_indices_list = list(motif_indices)

    motif_indices_tensor = torch.tensor(motif_indices_list)
    
    return motif_indices_tensor

# Define a function that detects  specific features
def has_feature(mol, feature_name, factory):
    feats = factory.GetFeaturesForMol(mol)
    for feat in feats:
        if feat.GetFamily() == feature_name:
            return 1
    return 0

# Defines the function that generates the binary fingerprint
def get_chemical_fingerprint(mol, factory):
    features = {
        "Donor": has_feature(mol, "Donor", factory),
        "Acceptor": has_feature(mol, "Acceptor", factory),
        "PosIonizable": has_feature(mol, "PosIonizable", factory),
        "NegIonizable": has_feature(mol, "NegIonizable", factory),
        "Aromatic": has_feature(mol, "Aromatic", factory)
    }
    
    fingerprint = 0

    fingerprint |= features["Donor"] << 4
    fingerprint |= features["Acceptor"] << 3
    fingerprint |= features["PosIonizable"] << 2
    fingerprint |= features["NegIonizable"] << 1
    fingerprint |= features["Aromatic"]
    
    return torch.tensor(fingerprint)

def get_submol(mol, atom_indices):
    submol = Chem.RWMol()
    
    # Used to store the mapping between the original atomic index and the atomic index in the new molecule
    new_atom_indices = {}
    
    # The corresponding atom is added to the new molecule
    for idx in atom_indices:
        atom = mol.GetAtomWithIdx(idx)
        new_idx = submol.AddAtom(atom)
        new_atom_indices[idx] = new_idx
    
    # Add the necessary keys
    for idx in atom_indices:
        for neighbor in mol.GetAtomWithIdx(idx).GetNeighbors():
            n_idx = neighbor.GetIdx()
            # If the neighbor atom is also in the subgraph, add the key
            if n_idx in atom_indices:
                # Check whether the key has been added to prevent duplicate additions
                if not submol.GetBondBetweenAtoms(new_atom_indices[idx], new_atom_indices[n_idx]):
                    # Obtain the bond type in the original molecule
                    bond_type = mol.GetBondBetweenAtoms(idx, n_idx).GetBondType()
                    # Connect the corresponding atom in the subgraph
                    submol.AddBond(new_atom_indices[idx], new_atom_indices[n_idx], bond_type)
    
    # Returns a non-writable numerator object
    return submol.GetMol()

# The function input is motifs list, and the output is f(atom_idx) = motif_idx
# Specifically, the function input is a list of tensors, each of which contains an atomic index in motif
# The output is a list where each element in the list represents the motif number of its corresponding atomic index
def map_atoms_to_motif_indices(motifs, k):
    # Determine the index of the largest atom to determine the size of the output map
    max_atom_idx = max([atom for motif in motifs for atom in motif])
    
    atom_to_motif_map = [0] * (max_atom_idx + 1)
    
    # Traverse each motif of the motifs list
    for motif_index, motif in enumerate(motifs):
        # Iterate over each atomic index in that motif
        for atom_idx in motif:
            # Set the motif number for each atomic index
            atom_to_motif_map[atom_idx] = motif_index + k
    
    return atom_to_motif_map

data_list = []
input_path = "dataset/zinc/raw/zinc.csv"
input_df = pd.read_csv(input_path, sep=',', dtype='str')
smiles_list = list(input_df['smiles'])
j = 0
for i in range(len(smiles_list)):
    print(i)
    s = smiles_list[i]
    # each example contains a single species
    mol = Chem.MolFromSmiles(s)
    if mol != None:  # ignore invalid mol objects
        # # convert aromatic bonds to double bonds
        # Chem.SanitizeMol(rdkit_mol,
        #                  sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        data = mol_to_graph_data_obj_simple(mol)
        # manually add mol id
        data.id = torch.tensor([i-j])  # id here is zinc id value, stripped of
        # leading zeros
        
        # Precompute section
        motifs, keys, frags = brics_decomp_ours(mol)
        data.motifs = motifs
        data.keys = keys
        num_atoms = data.x.size()[0]
        
        # Task D: Motif property fingerprint prediction learning precompute part
        phlist = []
        # Initialize the chemical feature factory
        fdefName = RDConfig.RDDataDir + '/BaseFeatures.fdef'
        # fdefName = 'pmapper_smarts_features.fdef'
        factory = rdMolChemicalFeatures.BuildFeatureFactory(fdefName)
        for sub_mol in frags:
            property_fingerprint = get_chemical_fingerprint(sub_mol, factory)
            phlist.append(property_fingerprint)
        data.num_ph = torch.tensor(len(phlist)).repeat(2, 2) 
        data.phlist = torch.stack(phlist)
        data.graph_ph = get_chemical_fingerprint(mol, factory)
            
        # Task C The pre-computed part of the MACCS fingerprint prediction task
        # MACCS keys for generating molecules
        maccs_key = MACCSkeys.GenMACCSKeys(mol)
        # print("len:", len(maccs_key))
        maccs_np = np.zeros(len(maccs_key))
        DataStructs.ConvertToNumpyArray(maccs_key, maccs_np)
        maccs_tensor = torch.tensor(maccs_np, dtype=torch.double)
        data.maccs_key = maccs_tensor
        
        # Record the size of the motif
        data.num_motifs = torch.tensor(len(motifs)).repeat(2, 2) 
        
        # End of precomputed section
        data.x = []
        data.edge_index = []
        data.edge_attr = []
        data_list.append(data)
        
    else:
        # If the data record is empty, it will be recorded, and it will be skipped without processing
        j += 1

if not os.path.exists('saved_models'):
    os.makedirs('saved_models')


# pickle Store data_list objects
with open('saved_models/predata_list_zinc.pkl', 'wb') as file:
    pickle.dump(data_list, file)




