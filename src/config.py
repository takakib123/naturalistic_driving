from pathlib import Path

# Repo root: this file lives at <root>/src/config.py, so parents[1] is the root.
BASE_DIR = Path(__file__).resolve().parents[1]

# Input data (raw videos, master table, gender labels).
DATA_DIR = BASE_DIR / "data"
# Generated artifacts (run outputs, checkpoints, decoded-frame cache, wandb logs).
ARTIFACTS_DIR = BASE_DIR / "artifacts"

CSV_PATH = DATA_DIR / "DEFADSMasterTableV1.csv"

VIDEO_ROOTS = {
    1: DATA_DIR / "Video1" / "Video1",
    2: DATA_DIR / "Video2" / "Video2",
    3: DATA_DIR / "Video3" / "Video3",
    4: DATA_DIR / "Video4" / "Video4",
}

OUTPUT_DIR = ARTIFACTS_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

# wandb writes runs to <WANDB_DIR>/wandb/; the trainers export this before importing wandb.
WANDB_DIR = ARTIFACTS_DIR

# Decoded-frame cache: each clip's sampled frames are decoded once and reused across epochs/rounds.
# Frames are downscaled to a CACHE_SHORT_EDGE short edge before caching (the image processor
# resizes to a 224 short edge + center-crops anyway), keeping the cache small (~3 GB vs ~60 GB raw).
FRAME_CACHE_DIR = ARTIFACTS_DIR / "frame_cache"
USE_FRAME_CACHE = True
CACHE_SHORT_EDGE = 256
CACHE_WARM_WORKERS = 32   # parallel processes used to pre-decode the cache

MODEL_NAME = "MCG-NJU/videomae-base"

LABEL_NAMES = (
    "Dance",
    "InteractWithRadio",
    "ScaryReaction",
    "TalkToSelf",
    "Tired",
    "TouchPassengerSeat",
    "WaveToLeft",
    "WaveToRight",
)
NUM_CLASSES = len(LABEL_NAMES)

NUM_FRAMES = 16
IMAGE_SIZE = 224

SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

BATCH_SIZE = 8
NUM_WORKERS = 8
NUM_EPOCHS = 60

LR_BACKBONE = 5e-6
LR_HEAD = 2e-5
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 2
GRAD_CLIP = 1.0
AMP = True

# Data filtering (parameterized so other cameras / video types can be used later)
DATA_VIDEO_TYPE = "Action"
DATA_CAMERA = "FrontWeb"

# Federated learning
FL_ROUNDS = 30
FL_LOCAL_EPOCHS = 2
FL_CLIENT_FRACTION = 1.0           # 1.0 = full participation (all clients each round)
FL_CLIENT_BATCH_SIZE = BATCH_SIZE
FED_OUTPUT_DIR = OUTPUT_DIR / "FL_results"   # each run gets its own timestamped subfolder

# ---------------------------------------------------------------------------
# TAPPFL: task-agnostic privacy-preserving federated learning
# The VideoMAE backbone (Feature Extractor f_Theta) is adversarially adapted so its
# 768-d representation z hides a sensitive attribute u (participant gender) while
# retaining task-relevant information about the input x. Only the backbone is
# FedAvg'd; the action head (decoder) stays frozen, and the privacy net g_Psi /
# MI estimator h_Omega are federation-shared and never communicated to the server.
# ---------------------------------------------------------------------------
GENDER_CSV = DATA_DIR / "participant_genders_manual.csv"   # Subject -> {male, female}
TAPPFL_OUTPUT_DIR = OUTPUT_DIR / "TAPPFL_results"          # one timestamped subfolder per run

TAPPFL_K = 2                 # number of sensitive-attribute classes (binary gender)
TAPPFL_ROUNDS = 30           # federated rounds (R)
TRADEOFF_LAMBDA = 0.5        # privacy<->utility trade-off (lambda): 1=utility only, 0=privacy only
K_ADV_STEPS = 2              # adversary (g_Psi) gradient steps per FE step
ADV_LR_MULT = 5.0            # g_Psi / h_Omega LR multiplier over the FE LR
W_WARMUP = 50                # adversary warm-up gradient steps per client (FE frozen)
# Spec default is 1e-3, but this VideoMAE backbone was fine-tuned at LR_BACKBONE=5e-6,
# so 1e-3 destroys utility in a single round. 5e-5 (~10x native) keeps the adversarial
# signal effective while preserving the pretrained representation. Tune per --lambda.
TAPPFL_LR_INIT = 5e-5        # FE learning rate (adversary base LR = this * ADV_LR_MULT)
TAPPFL_CLIP = 10.0           # gradient clipping L2 norm for all networks
LABEL_SMOOTH = 0.1           # label smoothing used for g_Psi updates (Step B / warm-up)
TAPPFL_X_POOL = 16           # spatial side S of the pooled-pixel x surrogate (3*S*S = x dim)
