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


GENDER_CSV = DATA_DIR / "participant_genders_manual.csv"   # Subject -> {male, female}
TAPPFL_OUTPUT_DIR = OUTPUT_DIR / "TAPPFL_results"          # one timestamped subfolder per run

# Follows the original TAPPFL local minimax (github.com/TAPPFL/TAPPFL): per batch, one
# feature-extractor update on total_loss = -lambda*L_adv + (1-lambda)*L_JSD, one adversary
# update (CE on the true private label), and one MI-estimator update -- no warm-up and no
# repeated adversary steps. lambda WEIGHTS THE PRIVACY (adversarial) TERM: lambda=1 => pure
# privacy (original default), lambda=0 => pure utility. FedAvg is uniform.
TAPPFL_K = 2                 # number of sensitive-attribute classes (binary gender)
TAPPFL_ROUNDS = 30           # federated rounds (R)
TAPPFL_LOCAL_EPOCHS = 5      # local epochs per client per round (original uses local_ep=10)
TRADEOFF_LAMBDA = 0.5        # lambda: weight on the privacy term (1=pure privacy, 0=pure utility)
# Original trains fe/adv/mi all at lr=0.01 from scratch. Here the FE is a *fine-tuned*
# VideoMAE, so it keeps a small LR; the from-scratch adversary/MI use a higher LR.
TAPPFL_LR_INIT = 5e-5        # FE (backbone) learning rate
TAPPFL_ADV_LR = 1e-3         # adversary g_Psi and MI estimator h_Omega learning rate
TAPPFL_CLIP = 10.0           # gradient clipping L2 norm for all networks (stability guard)
TAPPFL_X_POOL = 16           # spatial side S of the pooled-pixel x surrogate (3*S*S = x dim)
# Cross-client gender-balanced replay buffer for the shared adversary g_Psi. Because each
# client is single-gender, training g_Psi on the current client alone makes it forget across
# clients (adv stuck at chance). Sampling a class-balanced batch from a buffer of recent z
# keeps g_Psi a competent gender classifier, so the FE gets a coherent "remove gender" signal.
TAPPFL_BUFFER_CAP = 256      # per-class capacity of the (z, gender) replay buffer
# Adversary relaunch: fooling one fixed g_Psi does NOT remove the attribute (a fresh probe
# still recovers it). So every N rounds we re-initialize g_Psi and re-train it to competence
# on the buffer BEFORE the encoder trains against it -> the encoder must beat a fresh attacker
# each round, aligning training with the fresh-probe evaluation.
TAPPFL_ADV_RESET_EVERY = 1      # re-initialize + re-warm g_Psi every N rounds (0 = never)
TAPPFL_ADV_WARMUP_STEPS = 300   # steps to train a freshly relaunched g_Psi on the buffer
# Utility is measured by retraining a fresh head on the FROZEN encoder (centrally, on the
# training subjects) -> test action accuracy. This measures task info retained in z, not the
# fit of a stale head. Privacy (gender leakage) is measured on the TRAINING (seen) clients.
TAPPFL_UTIL_HEAD_EPOCHS = 150   # epochs to train the fresh MLP utility head on frozen z
