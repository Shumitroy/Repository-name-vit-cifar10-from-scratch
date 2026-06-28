# ==============================
# Dataset
# ==============================

DATA_DIR = "data"
BATCH_SIZE = 64
VAL_SPLIT = 0.1
NUM_WORKERS = 2


# ==============================
# Model
# ==============================

IMAGE_SIZE = 32
PATCH_SIZE = 4
IN_CHANNELS = 3
NUM_CLASSES = 10

EMBED_DIM = 128
NUM_LAYERS = 4
NUM_HEADS = 4
MLP_DIM = 256
DROPOUT = 0.1


# ==============================
# Training
# ==============================

NUM_EPOCHS = 20
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
SEED = 42


# ==============================
# Paths
# ==============================

CHECKPOINT_PATH = "checkpoints/best_model.pth"
CONFUSION_MATRIX_PATH = "outputs/confusion_matrix/confusion_matrix.png"

# ==============================
# Output Files
# ==============================

HISTORY_PATH = "outputs/history.csv"
LOSS_CURVE_PATH = "outputs/loss_curve.png"
ACCURACY_CURVE_PATH = "outputs/accuracy_curve.png"