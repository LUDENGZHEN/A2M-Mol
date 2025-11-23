import sys
import os
# Put the parent directory path into sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import torch
from torch_geometric.data import DataLoader
import torch.optim as optim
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
from utils.splitters import scaffold_split, random_split, random_scaffold_split
import torch.distributed as dist
from utils.loader import MoleculeDataset

# for AUC margin loss
from libauc.losses import AUCMLoss
from libauc.optimizers import PESG
import tensorflow as tf
import multiprocessing
from multiprocessing import Manager, Pool

cls_dataset = ["ogbg-molclintox", "ogbg-molbace", "ogbg-molbbbp", "ogbg-molsider", "ogbg-moltox21", "ogbg-moltoxcast", "ogbg-molhiv", "ogbg-molmuv"]
reg_mol_dataset = ["ogbg-molesol", "ogbg-molfreesolv", "ogbg-mollipo"]
reg_qm_dataset = ["qm7", "qm8", "qm9"] 

def set_all_seeds(SEED):
    # REPRODUCIBILITY
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    

def train_cls(model, device, loader, optimizer, criterion, linear, optimizer_linear, grad_clip=0.):
    loss_list = []
    model.train()
    linear.train()

    for step, batch in enumerate(loader):
        batch = batch.to(device)
        # if step == 0:
        #     print(batch.y[:100])
        if batch.x.shape[0] == 1 or batch.batch[-1] == 0:
            pass
        else:
            optimizer.zero_grad()
            optimizer_linear.zero_grad()
            h = model(batch)
            h_graph = global_mean_pool(h, batch.batch)
            pred = linear(h_graph)
            # print("pred size: ", pred.shape)
            # print("batch.y size: ", batch.y.shape) 
            total_loss = torch.tensor(0.0).to(device).requires_grad_()  # Initialize total_loss and make sure it takes gradients
            for task_id in range(task):
                is_labeled = batch.y[:,task_id] == batch.y[:,task_id]
                pred_single = pred[:,task_id].to(torch.float32)[is_labeled].reshape(-1, 1)
                y_true_single = batch.y[:,task_id].to(torch.float32)[is_labeled].reshape(-1, 1)
                # print("Y max: ", y_true_single.max())
                if torch.sum(y_true_single) == 0:
                    continue
                # Make sure both tensors are on the same device
                pred_single = pred_single.to(device)
                y_true_single = y_true_single.to(device)
                loss = criterion(pred_single, y_true_single)
                if loss.requires_grad:  
                    total_loss = total_loss + loss  
                    loss_list.append(loss.item())
                
            total_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_value_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer_linear.step()

    return statistics.mean(loss_list)

def train_reg_mol(model, device, loader, optimizer, criterion, linear, optimizer_linear, grad_clip=0.):
    loss_list = []
    model.train()
    linear.train()

    for step, batch in enumerate(loader):
        batch = batch.to(device)
        # if step == 0:
        #     print(batch.y[:100])
        if batch.x.shape[0] == 1 or batch.batch[-1] == 0:
            pass
        else:
            optimizer.zero_grad()
            optimizer_linear.zero_grad()
            h = model(batch)
            h_graph = global_mean_pool(h, batch.batch)
            pred = linear(h_graph)
            # print("pred size: ", pred.shape)
            # print("batch.y size: ", batch.y.shape) 
            total_loss = torch.tensor(0.0).to(device).requires_grad_()  
            for task_id in range(task):
                is_labeled = batch.y[:,task_id] == batch.y[:,task_id]
                pred_single = pred[:,task_id].to(torch.float32)[is_labeled].reshape(-1, 1)
                y_true_single = batch.y[:,task_id].to(torch.float32)[is_labeled].reshape(-1, 1)
                # print("Y max: ", y_true_single.max())
                if torch.sum(y_true_single) == 0:
                    continue
                pred_single = pred_single.to(device)
                y_true_single = y_true_single.to(device)
                loss = criterion(pred_single, y_true_single)
                if loss.requires_grad:  
                    total_loss = total_loss + loss 
                    loss_list.append(loss.item())
                
            total_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_value_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer_linear.step()

    return statistics.mean(loss_list)

def train_reg_qm(model, device, loader, optimizer, criterion, linear, optimizer_linear, grad_clip=0.):
    loss_list = []
    model.train()
    linear.train()

    for step, batch in enumerate(loader):
        batch = batch.to(device)
        # if step == 0:
        #     print(batch.y[:100])
        if batch.x.shape[0] == 1 or batch.batch[-1] == 0:
            pass
        else:
            optimizer.zero_grad()
            optimizer_linear.zero_grad()
            h = model(batch)
            h_graph = global_mean_pool(h, batch.batch)
            pred = linear(h_graph).float()
            # print("pred size: ", pred.shape)
            # print("batch.y size: ", batch.y.shape) 
            total_loss = criterion(pred.view(-1), batch.y.float())
            total_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_value_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer_linear.step()
            loss_list.append(total_loss.item())

    return statistics.mean(loss_list)

@torch.no_grad()
def eval(model, linear, device, loader, evaluator):
    model.eval()
    y_true = []
    y_pred = []

    for step, batch in enumerate(loader):    
        batch = batch.to(device)

        if batch.x.shape[0] == 1:
            pass
        else:
            h = model(batch)
            h_graph = global_mean_pool(h, batch.batch)
            pred = linear(h_graph)
            y_true.append(batch.y[:,0:task].view(pred.shape).detach().cpu()) # remove random forest pred
            y_pred.append(pred.detach().cpu())

    y_true = torch.cat(y_true, dim=0).numpy()
    y_pred = torch.cat(y_pred, dim=0).numpy()

    input_dict = {"y_true": y_true,
                  "y_pred": y_pred}

    return evaluator.eval(input_dict)

@torch.no_grad()
def eval_qm(model, linear, device, loader, reg_criterion):
    model.eval()
    y_true = []
    y_pred = []

    for step, batch in enumerate(loader):    
        batch = batch.to(device)

        if batch.x.shape[0] == 1:
            pass
        else:
            h = model(batch)
            h_graph = global_mean_pool(h, batch.batch)
            pred = linear(h_graph)
            y_true.append(batch.y)
            y_pred.append(pred)
    
    y_true = torch.cat(y_true, dim=0)
    y_pred = torch.cat(y_pred, dim=0)
    
    return reg_criterion(y_pred.view(-1), y_true).item()

def load_matching_parameters(model, trained_stat_dict):
    new_stat_dict = OrderedDict()
    for param_tensor in model.state_dict():
        if param_tensor in trained_stat_dict:
            if trained_stat_dict[param_tensor].shape == model.state_dict()[param_tensor].shape:
                new_stat_dict[param_tensor] = trained_stat_dict[param_tensor]
            else:
                logging.info(f'Skip loading of {param_tensor} due to size mismatch.')
        else:
            logging.info(f'{param_tensor} not found in the saved state_dict.')
    model.load_state_dict(new_stat_dict, strict=False)

def finetune(params, gpu_id):
    
    use_gpu = params.get("use_gpu", True)
    random_seed = params.get("random_seed")
    dataset = params.get("dataset")
    batch_size = params.get("batch_size")
    lr = params.get("lr")
    gamma = params.get("gamma", 300)
    margin = params.get("margin", 1.0)
    weight_decay = params.get("weight_decay", 1e-5)
    epochs = params.get("epochs", 250)
    dropout = params.get("dropout")
    num_layers = params.get("num_layers") 
    hidden_channels = params.get("hidden_channels") 
    checkpoint_path = params.get("checkpoint_path") 
    best_pth = params.get("best_pth") 
    
    args_init = ArgsInit()
    args = args_init.args
    args.dropout=dropout
    args.dataset=dataset
    args.use_gpu=use_gpu
    args.random_seed=random_seed
    args.batch_size=batch_size
    args.lr=lr
    args.gamma=gamma
    args.margin=margin
    args.weight_decay=weight_decay
    args.epochs=epochs
    args.conv_encode_edge=True
    args.num_layers=num_layers
    args.t=1.0
    args.learn_t=True
    args.gcn_aggr='softmax'
    args.loss='auroc'
    args.optimizer='pesg'
    args.hidden_channels=hidden_channels
    
    args_init.save_exp()
    
    if args.use_gpu:
        device = torch.device("cuda")
    else:
        device = torch.device('cpu')
        
    cls_criterion = torch.nn.BCEWithLogitsLoss()
    reg_criterion = torch.nn.MSELoss()
    vad_criterion = torch.nn.L1Loss()
    # https://github.com/Optimization-AI/LibAUC
    aucm_criterion = AUCMLoss(device=device)
    
    global task
    
    sub_dir = 'BS_{}-NF_{}'.format(args.batch_size, args.feature)
    set_all_seeds(args.random_seed)
    if args.dataset in cls_dataset or args.dataset in reg_mol_dataset:
        dataset = PygGraphPropPredDataset(name=args.dataset)
        args.num_tasks = dataset.num_tasks
        task = dataset.num_tasks
        evaluator = Evaluator(args.dataset)
    elif args.dataset in reg_qm_dataset:
        dataset = MoleculeDataset('dataset/' + args.dataset, dataset=args.dataset)
        if args.dataset=='qm7':
            args.num_tasks = 1
        elif args.dataset=='qm8' or args.dataset=='qm9':
            args.num_tasks = 12
        task = args.num_tasks

    if args.feature == 'full':
        pass
    elif args.feature == 'simple':
        print('using simple feature')
        # only retain the top two node/edge features
        dataset.data.x = dataset.data.x[:, :2]
        dataset.data.edge_attr = dataset.data.edge_attr[:, :2]

    set_all_seeds(args.random_seed)
    dataset_str = args.dataset.replace("-", "_")
    if args.dataset in cls_dataset or args.dataset in reg_mol_dataset:
        smiles_list = pd.read_csv('dataset/' + dataset_str + '/mapping/mol.csv.gz')['smiles'].tolist()
    elif args.dataset in reg_qm_dataset:
        smiles_list = pd.read_csv('dataset/' + args.dataset + '/raw/' + args.dataset + '.csv')['smiles'].tolist()
    # scaffold spilt
    train_dataset, valid_dataset, test_dataset = scaffold_split(dataset, smiles_list, null_value=0, frac_train=0.8,frac_valid=0.1, frac_test=0.1)
    
    # # random spilt
    # train_dataset, valid_dataset, test_dataset = random_split(dataset=dataset, null_value=0, frac_train=0.8,frac_valid=0.1, frac_test=0.1)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,  
                              num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=0)


    set_all_seeds(args.random_seed)
    # model = DeeperGCN(args).to(device)
    model = GNN_graphpred(args.num_layers, args.hidden_channels, task, JK = "last", drop_ratio = args.dropout).to(device)
    linear = torch.nn.Linear(args.hidden_channels, args.num_tasks).to(device)
    # torch.nn.init.kaiming_uniform_(linear.weight, nonlinearity='relu')
    # torch.nn.init.kaiming_normal_(linear.weight, nonlinearity='relu')
    
    # Loading pre-trained models
    if True:
        args.model_load_path = checkpoint_path
        logging.info("Used Parameter from: " + str(args.model_load_path))   # 已测试
        checkpoint = torch.load(args.model_load_path)
        load_matching_parameters(model, checkpoint['model_state_dict'])
        # model.load_state_dict(checkpoint['model_state_dict'])
        # Continue from here or do evaluation

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_linear = optim.Adam(linear.parameters(), lr=args.lr, weight_decay=args.decay)

    # save 
    datetime_now = '2025-04-04'
    pretrained_prefix = 'pre_' if args.pretrained else ''
    virtual_node_prefilx = '-vt' if args.add_virtual_node else ''
    args.configs = '[%s]Train_%s_im_%.4f_rd_%s_%s%s-FP_%s_%s_wd_%s_lr_%s_B_%s_E_%s_%s_%s_g_%s_m_%s'%(datetime_now, args.dataset, args.imratio,  args.random_seed, pretrained_prefix, args.model_name, virtual_node_prefilx, args.activations, args.weight_decay, args.lr, args.batch_size, args.epochs,  args.loss, args.optimizer, args.gamma, args.margin)
    logging.info(args.save)  
    logging.info(args.configs)      

    if args.dataset in cls_dataset:
        results = {'highest_valid': 0,
                    'final_train': 0,
                    'final_test': 0,
                    'highest_train': 0}
    elif args.dataset in reg_mol_dataset or args.dataset in reg_qm_dataset:
            results = {
                'lowest_valid': 100000,
                'final_train': 0,
                'final_test': 0,
                'lowest_train': 100000
            }
    start_time = time.time()
    start_time_local = time.time()
    
    writer = tf.summary.create_file_writer(args.save_dir)
    
    for epoch in range(1, args.epochs + 1):
        if args.dataset in cls_dataset:
            epoch_loss = train_cls(model, device, train_loader, optimizer, cls_criterion, linear, optimizer_linear, grad_clip=args.grad_clip)
        
            #logging.info('Evaluating...')
            train_result = eval(model, linear, device, train_loader, evaluator)['rocauc']
            valid_result = eval(model, linear, device, valid_loader, evaluator)['rocauc']
            test_result = eval(model, linear, device, test_loader, evaluator)['rocauc']

            # logging.info("Epoch:%s, train_auc:%.4f, valid_auc:%.4f, test_auc:%.4f, lr:%.4f, time:%.4f"%(epoch, train_result, valid_result, test_result, optimizer.lr, time.time()-start_time_local))
            logging.info("Epoch:%s, train_auc:%.4f, valid_auc:%.4f, test_auc:%.4f, time:%.4f"%(epoch, train_result, valid_result, test_result, time.time()-start_time_local))
            with writer.as_default():
                # In each epoch, record indicators and other information
                tf.summary.scalar('loss', epoch_loss, step=epoch)
                tf.summary.scalar('train_auc', train_result, step=epoch)
                tf.summary.scalar('valid_auc', valid_result, step=epoch)
                tf.summary.scalar('test_auc', test_result, step=epoch)
                # tf.summary.scalar('lr', optimizer.lr, step=epoch)
                tf.summary.scalar('time', time.time()-start_time_local, step=epoch)
                writer.flush()
                start_time_local = time.time()
            # model.print_params(epoch=epoch)

            if train_result > results['highest_train']:
                results['highest_train'] = train_result

            if valid_result > results['highest_valid']:
                results['highest_valid'] = valid_result
                results['final_train'] = train_result
                results['final_test'] = test_result
                
                save_ckpt(model, optimizer,
                        round(epoch_loss, 4), epoch,
                        args.model_save_path,
                        sub_dir, name_post='valid_best_AUC-FP_E_%s_R%s'%(epoch, args.random_seed))
                
        elif args.dataset in reg_mol_dataset:
            epoch_loss = train_reg_mol(model, device, train_loader, optimizer, reg_criterion, linear, optimizer_linear, grad_clip=args.grad_clip)
        
            #logging.info('Evaluating...')
            train_result = eval(model, linear, device, train_loader, evaluator)[dataset.eval_metric]
            valid_result = eval(model, linear, device, valid_loader, evaluator)[dataset.eval_metric]
            test_result = eval(model, linear, device, test_loader, evaluator)[dataset.eval_metric]

            # logging.info("Epoch:%s, train_rmse:%.4f, valid_rmse:%.4f, test_rmse:%.4f, lr:%.4f, time:%.4f"%(epoch, train_result, valid_result, test_result, optimizer.lr, time.time()-start_time_local))
            logging.info("Epoch:%s, train_rmse:%.4f, valid_rmse:%.4f, test_rmse:%.4f, time:%.4f"%(epoch, train_result, valid_result, test_result, time.time()-start_time_local))
            with writer.as_default():
                tf.summary.scalar('loss', epoch_loss, step=epoch)
                tf.summary.scalar('train_rmse', train_result, step=epoch)
                tf.summary.scalar('valid_rmse', valid_result, step=epoch)
                tf.summary.scalar('test_rmse', test_result, step=epoch)
                # tf.summary.scalar('lr', optimizer.lr, step=epoch)
                tf.summary.scalar('time', time.time()-start_time_local, step=epoch)
                writer.flush()
            start_time_local = time.time()
            # model.print_params(epoch=epoch)

            if train_result < results['lowest_train']:
                results['lowest_train'] = train_result

            if valid_result < results['lowest_valid']:
                results['lowest_valid'] = valid_result
                results['final_train'] = train_result
                results['final_test'] = test_result
                
                save_ckpt(model, optimizer,
                        round(epoch_loss, 4), epoch,
                        args.model_save_path,
                        sub_dir, name_post='valid_best_rmse-FP_E_%s_R%s'%(epoch, args.random_seed))

        elif args.dataset in reg_qm_dataset:
            epoch_loss = train_reg_qm(model, device, train_loader, optimizer, vad_criterion, linear, optimizer_linear, grad_clip=args.grad_clip)
        
            #logging.info('Evaluating...')
            train_result = eval_qm(model, linear, device, train_loader, vad_criterion)
            valid_result = eval_qm(model, linear, device, valid_loader, vad_criterion)
            test_result = eval_qm(model, linear, device, test_loader, vad_criterion)

            # logging.info("Epoch:%s, train_mae:%.4f, valid_mae:%.4f, test_mae:%.4f, lr:%.4f, time:%.4f"%(epoch, train_result, valid_result, test_result, optimizer.lr, time.time()-start_time_local))
            logging.info("Epoch:%s, train_mae:%.4f, valid_mae:%.4f, test_mae:%.4f, time:%.4f"%(epoch, train_result, valid_result, test_result, time.time()-start_time_local))
            with writer.as_default():
                tf.summary.scalar('loss', epoch_loss, step=epoch)
                tf.summary.scalar('train_mae', train_result, step=epoch)
                tf.summary.scalar('valid_mae', valid_result, step=epoch)
                tf.summary.scalar('test_mae', test_result, step=epoch)
                # tf.summary.scalar('lr', optimizer.lr, step=epoch)
                tf.summary.scalar('time', time.time()-start_time_local, step=epoch)
                writer.flush()
            start_time_local = time.time()
            # model.print_params(epoch=epoch)

            if train_result < results['lowest_train']:
                results['lowest_train'] = train_result

            if valid_result < results['lowest_valid']:
                results['lowest_valid'] = valid_result
                results['final_train'] = train_result
                results['final_test'] = test_result
                
                save_ckpt(model, optimizer,
                        round(epoch_loss, 4), epoch,
                        args.model_save_path,
                        sub_dir, name_post='valid_best_mae-FP_E_%s_R%s'%(epoch, args.random_seed))
            
    logging.info("%s" % results)

    end_time = time.time()
    total_time = end_time - start_time
    if args.dataset in cls_dataset:
        with writer.as_default():
            # After training, record the overall best performance and total training time
            tf.summary.scalar('highest_train', results['highest_train'], step=args.epochs)
            tf.summary.scalar('highest_valid', results['highest_valid'], step=args.epochs)
            tf.summary.scalar('final_train', results['final_train'], step=args.epochs)
            tf.summary.scalar('final_test', results['final_test'], step=args.epochs)
            tf.summary.scalar('total time', total_time, step=args.epochs) 
            writer.flush()
    elif args.dataset in reg_mol_dataset or args.dataset in reg_qm_dataset:
        with writer.as_default():
            tf.summary.scalar('lowest_train', results['lowest_train'], step=args.epochs)
            tf.summary.scalar('lowest_valid', results['lowest_valid'], step=args.epochs)
            tf.summary.scalar('final_train', results['final_train'], step=args.epochs)
            tf.summary.scalar('final_test', results['final_test'], step=args.epochs)
            tf.summary.scalar('total time', total_time, step=args.epochs)  
            writer.flush()  
      
    logging.info('Total time: {}'.format(time.strftime('%H:%M:%S', time.gmtime(total_time))))
    writer.close()
    return results

def run_experiment(params, gpu_queue):
    gpu_id = gpu_queue.get()  # Get a GPU ID from the queue
    # torch.cuda.set_device(gpu_id) 
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    try:
        print("GPU's NUM: ", gpu_id)
        result = finetune(params, gpu_id) 
    finally:
        gpu_queue.put(gpu_id)  # After use, put the GPU ID back into the queue
    return result

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')  # Suitable for using CUDA in multiple processes
    manager = Manager()
    gpu_queue = manager.Queue(maxsize=100)  # Creating a queue using a manager

    # Add GPU to the queue
    for gpu_id in [4, 5, 6, 7]:  # From 4 to 7, since we have 4 GPUs, each is repeated three times
        gpu_queue.put(gpu_id)
        gpu_queue.put(gpu_id)
        gpu_queue.put(gpu_id)
    
    qsize = gpu_queue.qsize()

    # The parameter set used by the model
    param_grid = {
        'random_seed': [0, 1],
        'lr': [0.005,0.0025], 
        'dropout': [0.2, 0.1], 
        'batch_size':[128, 256, 512] 
    }
    
    # The dataset to be trained and validated
    dataset = ["ogbg-molclintox", "ogbg-molbace", "ogbg-molbbbp", "ogbg-molsider", "ogbg-moltox21", "ogbg-moltoxcast", "ogbg-molhiv", "ogbg-molmuv"]     
    # dataset = ["ogbg-molesol", "ogbg-molfreesolv", "ogbg-mollipo"]
    # dataset = ["qm7", "qm8", "qm9"]  
    
    # Set epoch number
    epoch_set = 130
    
    for one_dataset in dataset:
        all_params = []
        if one_dataset in cls_dataset:
            results = {
                'highest_valid': 0,
                'final_train': 0,
                'final_test': 0,
                'highest_train': 0
            }
        elif one_dataset in reg_mol_dataset or one_dataset in reg_qm_dataset:
            results = {
                'lowest_valid': 0,
                'final_train': 0,
                'final_test': 0,
                'lowest_train': 0
            }
        results_df = pd.DataFrame(columns=['random_seed', 'lr', 'dropout', 'num_layers', 'hidden_channels', 'batch_size'] + list(results.keys()))
        
        # Group 1
        for random_seed in param_grid['random_seed']:
            for lr in param_grid['lr']:
                for batch_size in param_grid['batch_size']:
                    for dropout in param_grid['dropout']:
                        params = {
                            "use_gpu": True,
                            "random_seed": random_seed,
                            "dataset": one_dataset,   
                            "batch_size": batch_size,
                            "lr": lr,
                            "gamma": 300,
                            "margin": 1.0,
                            "weight_decay": 1e-5,
                            "epochs": epoch_set,   
                            "dropout": dropout,

                            "num_layers": 7,    
                            "hidden_channels": 128,    
                            "checkpoint_path": './model_record/zinc-DATA_res+-B_gen-C_7-L_128-HC_0.0-DP_300.0-GA_1.0-T_True-LT_1.0-P_False-LP_0.0-Y_False-LY_False-MN_False-LMS_1-RS_512-BS_0.01-LR/model_ckpt/BS_512-NF_full_Task_1_3_4_5_loss_smaller_E_28_R1.pth'
                            
                        }
                        all_params.append(params)

        # Group 2
        for random_seed in param_grid['random_seed']:
            for lr in param_grid['lr']:
                for batch_size in param_grid['batch_size']:
                    for dropout in param_grid['dropout']:
                        params = {
                            "use_gpu": True,
                            "random_seed": random_seed,
                            "dataset": one_dataset,   
                            "batch_size": batch_size,
                            "lr": lr,
                            "gamma": 300,
                            "margin": 1.0,
                            "weight_decay": 1e-5,
                            "epochs": epoch_set,   
                            "dropout": dropout,
                            "num_layers": 7,    
                            "hidden_channels": 256,   
                            "checkpoint_path": './model_record/zinc-DATA_res+-B_gen-C_7-L_256-HC_0.0-DP_300.0-GA_1.0-T_True-LT_1.0-P_False-LP_0.0-Y_False-LY_False-MN_False-LMS_1-RS_512-BS_0.01-LR/model_ckpt/BS_512-NF_full_Task_1_3_4_5_loss_smaller_E_48_R1.pth'
                            
                            }
                        all_params.append(params)
        
        # Group 3
        for random_seed in param_grid['random_seed']:
            for lr in param_grid['lr']:
                for batch_size in param_grid['batch_size']:
                    for dropout in param_grid['dropout']:
                        params = {
                            "use_gpu": True,
                            "random_seed": random_seed,
                            "dataset": one_dataset,   
                            "batch_size": batch_size,
                            "lr": lr,
                            "gamma": 300,
                            "margin": 1.0,
                            "weight_decay": 1e-5,
                            "epochs": epoch_set,  
                            "dropout": dropout,
                            "num_layers": 13,    
                            "hidden_channels": 128,    
                            "checkpoint_path": './model_record/zinc-DATA_res+-B_gen-C_13-L_128-HC_0.0-DP_300.0-GA_1.0-T_True-LT_1.0-P_False-LP_0.0-Y_False-LY_False-MN_False-LMS_1-RS_512-BS_0.01-LR/model_ckpt/BS_512-NF_full_Task_1_3_4_5_loss_smaller_E_44_R1.pth'
                            
                            }
                        all_params.append(params)
                        
        # Group 4
        for random_seed in param_grid['random_seed']:
            for lr in param_grid['lr']:
                for batch_size in param_grid['batch_size']:
                    for dropout in param_grid['dropout']:
                        params = {
                            "use_gpu": True,
                            "random_seed": random_seed,
                            "dataset": one_dataset,   
                            "batch_size": batch_size,
                            "lr": lr,
                            "gamma": 300,
                            "margin": 1.0,
                            "weight_decay": 1e-5,
                            "epochs": epoch_set,   
                            "dropout": dropout,
                            "num_layers": 13,    
                            "hidden_channels": 256,    
                            "checkpoint_path": './model_record/zinc-DATA_res+-B_gen-C_13-L_256-HC_0.0-DP_300.0-GA_1.0-T_True-LT_1.0-P_False-LP_0.0-Y_False-LY_False-MN_False-LMS_1-RS_512-BS_0.01-LR/model_ckpt/BS_512-NF_full_Task_1_3_4_5_loss_smaller_E_38_R1.pth'
                            
                            }
                        all_params.append(params)

        
        with Pool(processes=qsize) as pool:  
            pool_results = pool.starmap(run_experiment, [(params, gpu_queue) for params in all_params])

        
        # Now fill results_df with data
        for idx, res in enumerate(pool_results):
            results_df.loc[idx] = [all_params[idx]['random_seed'],
                                all_params[idx]['lr'],
                                all_params[idx]['dropout'],
                                all_params[idx]['num_layers'],
                                all_params[idx]['hidden_channels'],
                                all_params[idx]['batch_size']] + list(res.values())
            
        # Export to Excel file
        results_df.to_excel(one_dataset+"_finetune_pretrain.xlsx", index=False)
