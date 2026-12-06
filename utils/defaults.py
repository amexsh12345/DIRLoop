"""Frozen constants used by DIR-Loop (not exposed on the CLI)."""

EMBED_DIM = 768
DEPTH = 4
MULTI_DEPTH = 0
FPS = 1
USE_VIDEO_FRAMES = 3
TEXT_DIM = 300

# DIR standardization (Supp. Sec. A)
DIR_STAT_DECAY = 0.99
DIR_NORM_EPS = 1e-4
DIR_NORM_TEMPERATURE = 1.0

# QES geometry
CONTROLLER_EPS = 1e-6
PRESERVE_QUERY_NORM = True
NORMALIZE_TARGET = True

# DGR clip bounds (Supp. Table: [0.8, 1.2])
DGR_CLIP_MIN = 0.8
DGR_CLIP_MAX = 1.2

TRAIN_LOG_INTERVAL = 50
