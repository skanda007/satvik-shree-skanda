"""
Shared constants for GPS-Free Drone Navigation Simulation.

NO PYGAME IMPORTS — colors are plain tuples, usable by any layer.
"""

# ═══════════════════════════════════════════════════════════════════
# COLORS (Military Command Center Palette)
# ═══════════════════════════════════════════════════════════════════

BLACK       = (0, 0, 0)
WHITE       = (255, 255, 255)
GRAY        = (128, 128, 128)
DARK_GRAY   = (40, 40, 40)
GREEN       = (0, 255, 100)
DARK_GREEN  = (0, 180, 60)
RED         = (255, 60, 60)
DARK_RED    = (180, 0, 0)
CYAN        = (0, 204, 255)
DARK_CYAN   = (0, 100, 140)
YELLOW      = (255, 200, 0)
ORANGE      = (255, 140, 0)
BLUE        = (0, 120, 255)
AMBER       = (255, 176, 0)
NIGHT_TINT  = (8, 18, 8)        # Fog-of-war dark green tint

# ═══════════════════════════════════════════════════════════════════
# VISUAL DESIGN SYSTEM (Section 9)
# ═══════════════════════════════════════════════════════════════════

BACKGROUND_COLOR  = (10, 12, 28)     # #0A0C1C
PANEL_BG_RGBA     = (15, 25, 60)     # + alpha 180
PANEL_ALPHA       = 180
PANEL_BORDER_COLOR = CYAN            # neon cyan
NEON_GREEN        = (0, 255, 100)    # #00FF64 — monospaced text color

# ═══════════════════════════════════════════════════════════════════
# NAVIGATION
# ═══════════════════════════════════════════════════════════════════

DRONE_SPEED       = 2.5
ARRIVAL_THRESHOLD = 10
NOISE_AMPLITUDE   = 0.5
K_NEIGHBORS       = 4

# ═══════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════

ORB_FEATURES   = 1000
SIFT_FEATURES  = 500
MIN_KEYPOINTS  = 10

# ═══════════════════════════════════════════════════════════════════
# MATCHING
# ═══════════════════════════════════════════════════════════════════

CONFIRM_THRESHOLD = 0.22
RETRY_THRESHOLD   = 0.15
LOWE_RATIO        = 0.75
MAX_RETRIES       = 2
MATCH_TIMEOUT     = 5.0

# ═══════════════════════════════════════════════════════════════════
# CONFIDENCE WEIGHTS
# ═══════════════════════════════════════════════════════════════════

W_ORB    = 0.4
W_SIFT   = 0.3
W_RANSAC = 0.2
W_EDGE   = 0.1

# ═══════════════════════════════════════════════════════════════════
# VISUAL / RENDERING
# ═══════════════════════════════════════════════════════════════════

REVEAL_BASE_RADIUS = 80
TRAIL_MAX_LEN      = 2000
GRID_SPACING       = 50
HUD_HEIGHT         = 80
MINIMAP_W          = 180

# ═══════════════════════════════════════════════════════════════════
# UI PANEL SYSTEM
# ═══════════════════════════════════════════════════════════════════

PANEL_BG            = (10, 12, 28)
PROCESS_LOG_MAX     = 5
STATUS_BANNER_TIME  = 3.0
SMOOTH_FACTOR       = 0.08

# ═══════════════════════════════════════════════════════════════════
# RESPONSIVE UI SCALING
# ═══════════════════════════════════════════════════════════════════

BASE_WIDTH          = 1280
BASE_HEIGHT         = 720
MIN_WINDOW_W        = 900
MIN_WINDOW_H        = 600

# ═══════════════════════════════════════════════════════════════════
# STATE MACHINE
# ═══════════════════════════════════════════════════════════════════

STATE_LOADING          = "LOADING"
STATE_MODE_SELECT      = "MODE_SELECT"
STATE_NODE_MARKING     = "NODE_MARKING"
STATE_NAVIGATING       = "NAVIGATING"
STATE_MISSION_COMPLETE = "MISSION_COMPLETE"
STATE_REPLAY           = "REPLAY"
STATE_POST_REPLAY      = "POST_REPLAY"
STATE_SETTINGS         = "SETTINGS"

SUB_MOVING     = "MOVING"
SUB_MATCHING   = "MATCHING"
SUB_RETRYING   = "RETRYING"
SUB_REPLANNING = "REPLANNING"
SUB_COMPLETE   = "COMPLETE"

# ═══════════════════════════════════════════════════════════════════
# NAVIGATION MODES
# ═══════════════════════════════════════════════════════════════════

NAV_MODE_MANUAL = "MANUAL_WAYPOINTS"
NAV_MODE_ASTAR  = "D*_LITE_ADAPTIVE"

# ═══════════════════════════════════════════════════════════════════
# VISUAL LOCALIZATION (GPS-Free)
# ═══════════════════════════════════════════════════════════════════

SEARCH_WINDOW_NORMAL  = 80
SEARCH_WINDOW_SEARCH  = 120
SEARCH_GRID_STEP      = 20
LOCALIZATION_INTERVAL = 3
TEMPORAL_WEIGHT       = 0.8
CONFIDENCE_LOW_THRESH = 0.20
CONFIDENCE_LOST_THRESH = 0.10
LOST_TIMEOUT          = 5.0
SPEED_NORMAL          = 2.5
SPEED_SEARCH          = 1.2
SPEED_LOST            = 0.5

# Localization Modes
LOC_NORMAL    = "NORMAL"
LOC_SEARCHING = "SEARCHING"
LOC_LOST      = "LOST"

# ═══════════════════════════════════════════════════════════════════
# HARDWARE ACCELERATION
# ═══════════════════════════════════════════════════════════════════

PROC_MODE_GPU = "GPU"
PROC_MODE_CPU = "CPU"
PROC_MODE_NPU = "NPU"

# ═══════════════════════════════════════════════════════════════════
# REPLAY SYSTEM
# ═══════════════════════════════════════════════════════════════════

REPLAY_EVENT_FAIL   = "FAIL"
REPLAY_EVENT_RETRY  = "RETRY"
REPLAY_EVENT_REPLAN = "REPLAN"

# ═══════════════════════════════════════════════════════════════════
# DESCRIPTOR CACHE
# ═══════════════════════════════════════════════════════════════════

DESC_CACHE_TTL = 5   # frames

# ═══════════════════════════════════════════════════════════════════
# ADAPTIVE SEARCH WINDOW
# ═══════════════════════════════════════════════════════════════════

SEARCH_WINDOW_TIGHT = 80   # Reduced window when confidence is high (>0.6)
