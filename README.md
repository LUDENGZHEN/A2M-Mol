# A Novel Multi-Perspective Framework for Molecule Pretraining: From Atom to Motif Views (A2M-Mol)
This project introduces a novel multi-perspective molecule modeling framework designed to advance molecular property prediction tasks, which are crucial for applications like drug discovery in the pharmaceutical industry. Our method addresses the common limitations of traditional graph neural network (GNN)-based approaches by incorporating chemical expert knowledge, such as functional groups (motifs), into the pretraining task design. This enables molecular models to better capture local chemical property information and deliver more accurate predictions on downstream tasks, such as solubility, toxicity, or reactivity.

![Multi-perspectiveandmulti-levelself-supervisedlearningtasksframework.](A2M-Mol.png)

The framework transforms molecules into motif-view graphs, where nodes are aggregated at the motif level (rather than individual atoms), offering a new perspective on molecular representation. Additionally, it leverages self-supervised learning tasks like motif fingerprint prediction and introduces cross-view contrastive learning tasks to strengthen molecular representations. Our extensive evaluations demonstrate superior performance over state-of-the-art baselines across diverse datasets and model architectures. 

## 1 Requirements

Please install the base packages using the following bash command. 
```bash
# Create a conda environment named A2M-Mol with Python version 3.7
conda create -n A2M-Mol python=3.7

# Activate the conda enviroment
conda activate A2M-Mol

# If you need to use the GPU version of PyTorch, you can refer to the following installation example (taking CUDA 11.1 as an example)
conda install pytorch torchvision torchaudio cudatoolkit=11.1 -c pytorch -y

# Install other packages using pip
pip install tensorflow==2.0.0 \
            torch-geometric==2.2.0 \
            ogb>=1.3.2 \
            dgl>=0.5.3 \
            numpy==1.20.3 \
            pandas==1.2.5 \
            scikit-learn==0.24.2 \
            libauc \
            pyg-lib==0.2.0 \
            rdkit==2022.9.3 \
            torch-cluster \
            torch-scatter \
            torch-sparse \
            torch-spline-conv \
            tqdm
```

## 2 Data Pre-processing
To ensure smooth and efficient pretraining, you need to pre-process the molecular data for pretraining. 

### Dataset Input Path Requirement
Please put dataset_process/zinc.csv into dataset/zinc/raw/zinc.csv.

``Note: In this project, unless otherwise specified, `"zinc"` generally refers to the "Zinc 250k" dataset.``

### Data Pre-processing for ZINC 250k
If you plan to perform pretraining experiments on the **ZINC 250k** datasets, you need to run the following Python script:

```bash
python pre_process/pre_process.py
```

This script will process the dataset and by default generate a file named `predata_list_zinc.pkl`, which includes the pre-processed results required for pretraining on ZINC 250k.  

## 3 Pretraining Model
We provide four pretrained models of different depths and widths in the **``model_record``** folder. If you want to pretrain your own model, run the following command.

```bash
python pretrain/pretrain.py --conv_encode_edge --num_layers 7 --block res+ --gcn_aggr softmax --t 1.0 --learn_t --dropout 0 \
            --dataset zinc \
            --batch_size 512 \
            --lr 0.01 \
            --gamma 300 \
            --margin 1.0 \
            --weight_decay 1e-5 \
            --random_seed 0 \
            --epochs 50 \
            --use_gpu \
            --hidden_channels 128 \
            --taska \
            --taskb \
            --taskc \
            --taskd
```

### Important Notes on Parameters:
- **`--num_layers` and `--hidden_channels`**: These define the depth (number of layers) and width (number of hidden channels) of the model, respectively. It is essential that their values match those used during finetuning.
- **`--dataset`**: Choose the dataset for pretraining:
    - `"zinc"`: Refers to the ZINC_250k subset.
- **Pretraining tasks (`--taska`, `--taskb`, `--taskc`, `--taskd`)**: These flags enable different pretraining tasks, contributing to the model's learning process. You can include or exclude tasks depending on your needs.

Upon completion of the pretraining process, the model generates a **pretrained model file**. This model serves as the starting point for finetuning on specific molecular property prediction tasks, leveraging the representations learned during this phase.

## 4 Finetuning Progress
To initiate the finetuning, run the following command:

```bash
  python finetune/finetune_autorun_based_on_pretrain.py
```

- The **`main` function** is where all key parameters and configurations for finetuning are specified.
- The sript supports assigning GPU depending on your GPU's capabilities and the size of the experiments.
- Use the **`param_grid`** variable to set up a grid of hyperparameters for experimentation.
- The **`dataset`** variable specifies which dataset(s) the model will be finetuned on.
- After finetuning, the output will be **raw data**, which typically contains predictions, model metrics, and logs from the experiment. 

### Dataset Configuration
**Classification Datasets**: `"ogbg-molclintox"`, `"ogbg-molbace"`,`"ogbg-molbbbp"`,`"ogbg-molsider"`,`"ogbg-moltox21"`,`"ogbg-moltoxcast"`,`"ogbg-molhiv"`, `"ogbg-molmuv"`

**Regression Datasets**: `"ogbg-molesol"`,`"ogbg-molfreesolv"`,`"ogbg-mollipo"`, `"qm7"`,`"qm8"`,`"qm9"`

- For ogbg dataset, the dataset can be downloaded automatically.
- For qm dataset, please put the `.csv` file in ``dataset_process`` into the following path: ``dataset/{dataset_name}/raw/{dataset_name}.csv``
- These datasets can be configured automatically as described in the ``dataset_process/init_dataset.py`` script. Please run it before finetuning.

## 5 Experimental Data Collation
This section describes how the data is prepared and processed for the project, including the organization of input data for classification and regression tasks, as well as the generation of additional result analysis files.

### Scripts for Data Preparation
   - The script `data_collation/collation_from_excel_cls.py` is used to organize data specifically for **classification tasks**.
   - The script `data_collation/collation_from_excel_reg.py` is used to organize data specifically for **regression tasks**.

### Set Input Data
   For example, the input data for these scripts is a file named `ogbg-hiv_finetune_pretrain.xlsx`, which contains raw experimental results. It is read into the program using the following command:  
   ```python
   df = pd.read_excel("ogbg-hiv_finetune_pretrain.xlsx")
   ```  
   You may need to adjust the file input path.

### Output Files
   After processing the data, three additional files are generated for further analysis:  

   - **Results Categorized by Hyperparameter Groups:**  
     This file organizes outputs based on specific hyperparameter groups, allowing users to examine how different parameter settings influence the results.  
     
   - **Results Sorted by Average Values:**  
     This file sorts the results by their average values, providing a clearer overview of performance trends across different configurations.  

   - **Linear Correlation Between Results and Hyperparameters:**  
     This file calculates the linear correlation between the results and hyperparameters, assisting in identifying significant relationships or patterns.  

   **Important Note:** To avoid confusion, it is recommended that the filenames for these outputs are clearly named to distinguish them from one another and from any previously existing files.


## 6 Figure-drawing
- **Script**: `draw_figure/representation_probing_ours.ipynb`
- **Purpose**: Generates figures for the **Representation Robustness** section of the paper.
- **Special Notes**:
  - Inspired by **MolMCL**: We modified their code to suit our needs and appreciate their contribution.
  - Dependency: `utils.splitters_draw` relies on MolMCL code.
  - Setup: To run this script, download MolMCL's code and extract it to the project's root directory.
  - Environment: Follow MolMCL's setup instructions.

## Acknowledgement
We acknowledge the use of the **HIG** code as the foundation for our work. Building upon this, we have incorporated numerous elements of our own, including pretraining and other enhancements. We sincerely thank the HIG team for their contributions and inspiration. For more details about HIG project, please visit HIG GitHub repository: `https://github.com/TencentYoutuResearch/HIG-GraphClassification`.


