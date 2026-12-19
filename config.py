import os
import torch


IN_COLAB = os.path.exists('/content')

if IN_COLAB:
    DATA_DIR = '/content/data'
    PROJECT_DIR = '/content/drive/MyDrive/Artificial Intelligence/Fourth year/Advanced Machine Learning/Project'
    OUTPUT_DIR = os.path.join(PROJECT_DIR, 'outputs')
else:
    DATA_DIR = './data'
    OUTPUT_DIR = './outputs'



#python run_scratch.py 1.0 (STL-10 (default))
#DATASET=imagenette python run_scratch.py 0.15
DATASET = os.environ.get('DATASET', 'stl10').lower()

if DATASET == 'stl10':
    IMAGE_SIZE = 96 #STL-10 images are 96x96
    MAIN_LABEL_FRAC = 1.0 #label fraction of the main experiments
elif DATASET == 'imagenette':
    IMAGE_SIZE = 160 #we use the 160px version of Imagenette (bigger images than STL-10)
    MAIN_LABEL_FRAC = 0.15 #15% of the labels -> same ratio as STL-10
    OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'imagenette')
else:
    raise ValueError(f'Unknown DATASET: {DATASET} (use stl10 or imagenette)')


TRAIN_SEED = int(os.environ.get('TRAIN_SEED', '0'))
if TRAIN_SEED != 0:
    OUTPUT_DIR = os.path.join(OUTPUT_DIR, f'seed{TRAIN_SEED}') #never overwrites the seed-0 files

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


#data constants
NUM_CLASSES = 10 #both STL-10 and Imagenette have 10 classes
VAL_FRAC    = 0.1 #part of the labelled train set we keep apart for validation (like VAL_FRAC in P7)
BATCH_SIZE  = 128
NUM_WORKERS = 2

#norm values
NORM_MEAN = 0.5
NORM_STD  = 0.2
SEED        = 0 


#training hyperparameters
LR           = 1e-3  
WEIGHT_DECAY = 1e-4
EPOCHS       = 100
