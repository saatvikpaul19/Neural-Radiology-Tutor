import os
import torch

DATA_ROOT = "./dataset"

IU_CSV = os.path.join(DATA_ROOT, "iu_xray_labels.csv")

IU_IMG_DIR = DATA_ROOT

SAVE_DIR = "./checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(SAVE_DIR, "best_multitask.pt")
VOCAB_PATH = os.path.join(SAVE_DIR, "vocab.pkl")


LABEL_COLUMNS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

NUM_LABELS = len(LABEL_COLUMNS)


BATCH_SIZE = 16
NUM_EPOCHS = 20
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
MAX_SEQ_LEN = 96

EMBED_DIM = 512
HIDDEN_DIM = 512
NUM_LAYERS = 1

LAMBDA_CLS = 1.0   
LAMBDA_TXT = 1.0   

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

EVIDENCE_TAG = "<EVIDENCE>"
FINDING_TAG = "<FINDING>"
REASON_TAG = "<REASON>"
