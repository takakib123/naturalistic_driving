# Naturalistic Driving — Action Recognition & Privacy-Preserving Federated Learning

Video action recognition on in-car naturalistic driving footage, with a federated-learning
setup and a **TAPPFL** privacy defense that stops the learned representation from leaking
participant **gender**.

- **Task:** classify 8 in-car actions from short video clips.
- **Model:** VideoMAE (`MCG-NJU/videomae-base`) — 16 frames @ 224×224 → 768-d clip
  representation → linear action head.
- **Data:** 77 participants, ~8 clips each (FrontWeb camera, "Action" clips).
- **Labels:** `Dance`, `InteractWithRadio`, `ScaryReaction`, `TalkToSelf`, `Tired`,
  `TouchPassengerSeat`, `WaveToLeft`, `WaveToRight`.
- **Sensitive attribute:** participant gender (binary), used only to *measure* and *defend
  against* attribute leakage.

Splits are **participant-level 70/15/15** (train/val/test), so no subject appears in two
splits.

---

## Repository layout

```
src/
  config.py                     # all paths + hyperparameters (single source of truth)
  data/dataset.py               # datasets, participant splits, frame cache, gender labels
  preprocessing/extract_genders.py   # derive participant gender labels from video frames
  training/
    train.py                    # centralized baseline training
    federated_train.py          # federated baseline (FedAvg, 1 client = 1 participant)
    tappfl_train.py             # TAPPFL: privacy-preserving federated training
  evaluation/
    evaluate.py                 # task metrics for a checkpoint
    attack_inference.py         # gender attribute-inference attack (MLP probe)
data/                           # CSVs + Video1..4 (raw clips)
artifacts/                      # outputs, frame_cache, wandb runs (git-ignored)
notebooks/                      # EDA
```

---

## Setup

```bash
pip install -r requirements.txt        # torch/torchvision already installed with CUDA
cp .env.example .env                   # then add your WANDB_API_KEY (or use --no-wandb)
```

All scripts are **modules** and must be run from the repo root:

```bash
python -m src.training.tappfl_train --help
```

Clips are decoded once into `artifacts/frame_cache/` and reused, so the first run is slower.

---

## Usage

```bash
# Centralized baseline  (no CLI args — configure via src/config.py)
python -m src.training.train

# Federated baseline (FedAvg; each participant is a client)
python -m src.training.federated_train --rounds 30

# TAPPFL — privacy-preserving federated training
python -m src.training.tappfl_train --rounds 30 --local-epochs 3 --lambda 0.5

# Evaluate a checkpoint on the task
python -m src.evaluation.evaluate --checkpoint <path/to/best_model.pt>

# Gender attribute-inference attack on a checkpoint
python -m src.evaluation.attack_inference --checkpoint <path/to/best_model.pt>
```

Each run writes a timestamped folder under `artifacts/outputs/` containing `checkpoints/`,
`metrics.json`, `round_history.json`, plots, and `train.log`.

---

## How TAPPFL works here

Three networks; **only the encoder is federated**:

| Network | Role | Communicated? |
| --- | --- | --- |
| `f_Θ` — VideoMAE encoder | produces the representation `z` | **yes** (FedAvg) |
| `g_Ψ` — privacy adversary (MLP) | predicts gender from `z` | no |
| `h_Ω` — JSD MI critic | estimates `I(x; z \| u)` | no |

Per batch (mirrors the original TAPPFL 1:1:1 minimax):

```
total_loss = -λ · CE(g_Ψ(z), gender) + (1-λ) · (-jsd_MI(h_Ω, x, z, gender))
```
one encoder step, one adversary step, one MI-critic step. **λ weights privacy**
(λ=1 → pure privacy, λ=0 → pure utility). Aggregation is uniform FedAvg.

Two adaptations to this dataset (documented in each run's `tappfl_config.json`):

1. **Gender-balanced replay buffer.** Each client is one participant, so each client is
   single-gender and a per-client adversary would forget across clients. A shared buffer of
   recent `(z, gender)` lets `g_Ψ` train on both genders every step.
2. **Adversary relaunch.** Fooling one fixed adversary does *not* remove the attribute. Each
   round `g_Ψ` is re-initialized and re-trained to competence on the current representation
   **before** the encoder trains against it, so the encoder must beat a *fresh* attacker.

---

## How results are measured

Both metrics **freeze the encoder** and train a fresh probe on the 768-d `z`:

- **Utility** — train a new MLP head (`768→256→8`) on the *training* subjects' `z`, report
  action accuracy on the *held-out test* subjects. (Measures task info retained in `z`, not
  the fit of a stale head.)
- **Privacy leakage** (`attack_inference.py`) — train a logistic gender probe on frozen `z`
  under **leave-one-participant-out**: for each person, train on all the others and predict
  theirs. Report **balanced accuracy** with a 95% CI bootstrapped over *participants*.

Baselines: gender majority ≈ 0.548, chance = 0.50. Leakage → 0.50 means gender is no longer
decodable; if the CI excludes 0.50 the representation demonstrably leaks.

Two measurement traps this codebase is built to avoid — both badly distort the result:

1. **Never split by clip.** Gender is constant per person, so a clip-level split lets the probe
   memorize *identity* and read gender off it: **0.885 clip-level vs 0.616 participant-level**
   on the very same features. Always group by participant.
2. **Don't starve the attacker.** Privacy is a *worst-case* property, and measured leakage
   scales with the attacker's training set — on one undefended encoder:
   **11 train participants → 0.574, 26 → 0.647, 52 (LOPO) → 0.741.** LOPO is the number to
   quote; the fractional split is reported only as a weak-attacker check.

Also note the effective sample size is the **participant count** (tens), not the clip count
(hundreds) — hence the participant-level bootstrap CI and the per-participant majority vote.

Checkpoints are selected in-run by `utility − leakage`, using a cheaper single-split logistic
probe (`tappfl_train.probe_gender_seen`); quote `attack_inference.py` for reported numbers.
