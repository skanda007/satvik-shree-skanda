"""
Intelligence subsystems — uncertainty heatmap, vision degradation,
decision explanation, learning memory, failure prediction, replay.

NO PYGAME IMPORTS.  Heatmap exposes grid data; rendering layer creates surfaces.
"""

import math
import time

import numpy as np
import cv2

from utils import clamp, euclidean_dist, lerp
from constants import (
    REPLAY_EVENT_FAIL, REPLAY_EVENT_RETRY, REPLAY_EVENT_REPLAN,
)


# ═══════════════════════════════════════════════════════════════════
# UNCERTAINTY HEATMAP (CONFIDENCE VISUALIZATION)
# ═══════════════════════════════════════════════════════════════════

class UncertaintyHeatmap:
    """Low-resolution grid that stores averaged confidence values.

    Updates only nearby cells using exponential smoothing.
    Exposes `self.grid` (numpy float32 array) — the rendering layer
    converts this to a visual overlay.
    """

    CELL_SIZE = 32
    SMOOTH_OLD = 0.7
    SMOOTH_NEW = 0.3

    def __init__(self, map_w, map_h):
        self.map_w = map_w
        self.map_h = map_h
        self.cols = max(1, map_w // self.CELL_SIZE)
        self.rows = max(1, map_h // self.CELL_SIZE)
        self.grid = np.full((self.rows, self.cols), 0.5, dtype=np.float32)
        self._frame = 0

    def update(self, drone_pos, confidence):
        """Update local grid cells near the drone with current confidence."""
        self._frame += 1
        cx = int(drone_pos[0]) // self.CELL_SIZE
        cy = int(drone_pos[1]) // self.CELL_SIZE

        # Update 3×3 local region only
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                gx = cx + dx
                gy = cy + dy
                if 0 <= gx < self.cols and 0 <= gy < self.rows:
                    old = self.grid[gy, gx]
                    self.grid[gy, gx] = self.SMOOTH_OLD * old + self.SMOOTH_NEW * confidence


# ═══════════════════════════════════════════════════════════════════
# VISION DEGRADATION MODES (ROBUSTNESS TESTING)
# ═══════════════════════════════════════════════════════════════════

class VisionDegradation:
    """Runtime toggle for vision degradation effects on the drone POV patch.

    Modes: CLEAR, NOISY, BLUR, LOW_VIS, AUTO
    AUTO mode adapts based on localization confidence.
    Effects are applied ONLY to the crop patch, not the full image.
    """

    MODES = ["CLEAR", "NOISY", "BLUR", "LOW_VIS", "AUTO"]

    def __init__(self):
        self._mode_idx = 4  # default to AUTO
        self._auto_mode = "CLEAR"
        self._auto_timer = 0.0
        self._auto_cooldown = 1.0  # seconds before mode switch

    @property
    def mode(self):
        if self.MODES[self._mode_idx] == "AUTO":
            return f"AUTO ({self._auto_mode})"
        return self.MODES[self._mode_idx]

    @property
    def effective_mode(self):
        """The actual degradation mode being applied."""
        if self.MODES[self._mode_idx] == "AUTO":
            return self._auto_mode
        return self.MODES[self._mode_idx]

    def cycle(self):
        """Cycle to next vision mode."""
        self._mode_idx = (self._mode_idx + 1) % len(self.MODES)
        return self.mode

    def update_auto(self, confidence, dt):
        """Update AUTO mode based on confidence (call every frame)."""
        if self.MODES[self._mode_idx] != "AUTO":
            return
        # Determine target mode
        if confidence > 0.6:
            target = "CLEAR"
        elif confidence > 0.3:
            target = "NOISY"
        else:
            target = "LOW_VIS"
        # Cooldown: must be stable for >= 1 second
        if target != self._auto_mode:
            self._auto_timer += dt
            if self._auto_timer >= self._auto_cooldown:
                self._auto_mode = target
                self._auto_timer = 0.0
        else:
            self._auto_timer = 0.0

    def apply(self, crop):
        """Apply degradation effect to a crop patch (in-place safe).

        Returns the degraded crop. Input crop is not modified.
        """
        if crop is None or crop.size == 0:
            return crop

        mode = self.effective_mode
        if mode == "CLEAR":
            return crop

        result = crop.copy()

        if mode == "NOISY":
            noise = np.random.normal(0, 25, result.shape).astype(np.int16)
            result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        elif mode == "BLUR":
            result = cv2.GaussianBlur(result, (7, 7), 0)

        elif mode == "LOW_VIS":
            result = np.clip(result.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)

        return result


# ═══════════════════════════════════════════════════════════════════
# DECISION EXPLANATION SYSTEM
# ═══════════════════════════════════════════════════════════════════

class DecisionExplainer:
    """Rolling log of the last N decision explanations.

    Text-only, lightweight. Each entry has a timestamp, message, and priority color.
    """

    MAX_ENTRIES = 5

    def __init__(self):
        self.entries = []  # [(timestamp, message, color), ...]

    def add(self, message, color=(0, 255, 100)):
        """Add a decision explanation entry."""
        self.entries.append((time.time(), message, color))
        if len(self.entries) > self.MAX_ENTRIES:
            self.entries.pop(0)

    def clear(self):
        self.entries.clear()

    @property
    def latest(self):
        """Return the most recent entry text, or empty string."""
        if self.entries:
            return self.entries[-1][1]
        return ""


# ═══════════════════════════════════════════════════════════════════
# LEARNING MODE (LIGHTWEIGHT MEMORY SYSTEM)
# ═══════════════════════════════════════════════════════════════════

class LearningMemory:
    """Avoid repeating known bad matches by tracking failure regions.

    Maintains a dictionary of grid_cell_id → failure_count.
    Penalizes scores in regions with high failure counts.
    Gradually decays counts over time.
    """

    GRID_SIZE = 64
    PENALTY_PER_FAILURE = 0.1
    DECAY_INTERVAL = 100  # frames between decay passes

    def __init__(self):
        self.failed_regions = {}  # (gx, gy) → failure_count
        self._frame = 0
        self.active = True

    def record_failure(self, pos):
        """Record a match failure at the given position."""
        cell = self._cell_id(pos)
        self.failed_regions[cell] = self.failed_regions.get(cell, 0) + 1

    def get_penalty(self, pos):
        """Get the score penalty for a given position."""
        if not self.active:
            return 0.0
        cell = self._cell_id(pos)
        count = self.failed_regions.get(cell, 0)
        return self.PENALTY_PER_FAILURE * count

    def adjust_score(self, original_score, pos):
        """Return adjusted score after applying failure penalty."""
        penalty = self.get_penalty(pos)
        return max(0.0, original_score - penalty)

    def tick(self):
        """Advance frame counter and decay failure counts periodically."""
        self._frame += 1
        if self._frame % self.DECAY_INTERVAL == 0:
            to_remove = []
            for cell in self.failed_regions:
                self.failed_regions[cell] = max(0, self.failed_regions[cell] - 1)
                if self.failed_regions[cell] <= 0:
                    to_remove.append(cell)
            for cell in to_remove:
                del self.failed_regions[cell]

    @property
    def penalized_count(self):
        """Number of currently penalized regions."""
        return len(self.failed_regions)

    def _cell_id(self, pos):
        return (int(pos[0]) // self.GRID_SIZE, int(pos[1]) // self.GRID_SIZE)


# ═══════════════════════════════════════════════════════════════════
# FAILURE PREDICTION SYSTEM (PROACTIVE WARNING)
# ═══════════════════════════════════════════════════════════════════

class FailurePrediction:
    """Predict difficult regions before failure by analyzing feature density.

    Step 1: Precompute ORB feature density map (one-time).
    Step 2: During navigation, check upcoming region for low density.
    """

    GRID_SIZE = 64
    DENSITY_THRESHOLD = 0.18
    CHECK_INTERVAL = 10  # check every N frames
    LOOKAHEAD_PX = 100   # pixels ahead in movement direction
    COOLDOWN = 2.0       # seconds between triggers
    MIN_DURATION = 1.0   # minimum warning duration

    def __init__(self, map_w, map_h):
        self.map_w = map_w
        self.map_h = map_h
        self.cols = max(1, map_w // self.GRID_SIZE)
        self.rows = max(1, map_h // self.GRID_SIZE)
        self.density_grid = np.zeros((self.rows, self.cols), dtype=np.float32)
        self._frame = 0
        self.warning_active = False
        self.warning_region = None  # (gx, gy) of warned cell
        self.warning_rect = None   # (x, y, w, h) pixel rect
        self._cooldown_timer = 0.0  # time since last warning ended
        self._active_timer = 0.0   # time current warning has been active

    def precompute(self, gray_image, orb_detector):
        """Precompute feature density for each grid cell (one-time).

        Counts ORB keypoints per cell and normalizes to [0, 1].
        """
        if orb_detector is None:
            return

        max_kp = 1  # avoid div by zero

        # Count keypoints in each cell
        for gy in range(self.rows):
            for gx in range(self.cols):
                x1 = gx * self.GRID_SIZE
                y1 = gy * self.GRID_SIZE
                x2 = min(x1 + self.GRID_SIZE, gray_image.shape[1])
                y2 = min(y1 + self.GRID_SIZE, gray_image.shape[0])

                cell_crop = gray_image[y1:y2, x1:x2]
                if cell_crop.size == 0:
                    continue

                try:
                    kps = orb_detector.detect(cell_crop, None)
                    count = len(kps) if kps else 0
                    self.density_grid[gy, gx] = float(count)
                    max_kp = max(max_kp, count)
                except Exception:
                    pass

        # Normalize to [0, 1]
        if max_kp > 0:
            self.density_grid /= max_kp

    def check_ahead(self, drone_pos, heading, confidence=1.0, dt=0.016):
        """Check the region ahead of the drone for low feature density.

        Returns True if warning should be displayed.
        Balanced trigger: (density<0.18 AND conf<0.35) OR (conf<0.20)
        With 2s cooldown and 1s minimum duration.
        """
        self._frame += 1

        # Update timers
        if self.warning_active:
            self._active_timer += dt
        else:
            self._cooldown_timer += dt

        if self._frame % self.CHECK_INTERVAL != 0:
            return self.warning_active

        # Lookahead position
        lx = drone_pos[0] + math.cos(heading) * self.LOOKAHEAD_PX
        ly = drone_pos[1] + math.sin(heading) * self.LOOKAHEAD_PX

        gx = int(lx) // self.GRID_SIZE
        gy = int(ly) // self.GRID_SIZE

        should_trigger = False
        if 0 <= gx < self.cols and 0 <= gy < self.rows:
            density = self.density_grid[gy, gx]
            # Balanced trigger condition
            if (density < self.DENSITY_THRESHOLD and confidence < 0.35) or (confidence < 0.20):
                should_trigger = True

        if should_trigger and not self.warning_active:
            # Check cooldown before activating
            if self._cooldown_timer >= self.COOLDOWN:
                self.warning_active = True
                self._active_timer = 0.0
                if 0 <= gx < self.cols and 0 <= gy < self.rows:
                    self.warning_region = (gx, gy)
                    self.warning_rect = (
                        gx * self.GRID_SIZE, gy * self.GRID_SIZE,
                        self.GRID_SIZE, self.GRID_SIZE
                    )
                return True
        elif self.warning_active:
            # Enforce minimum duration before deactivating
            if not should_trigger and self._active_timer >= self.MIN_DURATION:
                self.warning_active = False
                self.warning_region = None
                self.warning_rect = None
                self._cooldown_timer = 0.0
                return False

        return self.warning_active

    def get_density_at(self, pos):
        """Get feature density at a position."""
        gx = int(pos[0]) // self.GRID_SIZE
        gy = int(pos[1]) // self.GRID_SIZE
        if 0 <= gx < self.cols and 0 <= gy < self.rows:
            return self.density_grid[gy, gx]
        return 0.0


# ═══════════════════════════════════════════════════════════════════
# REPLAY SYSTEM (ENHANCED)
# ═══════════════════════════════════════════════════════════════════

class ReplaySystem:
    """Enhanced replay system with smooth interpolation, event markers,
    timeline, speed control, pause/resume, seek, and timestamp display.
    """

    SPEEDS = [0.05, 0.1, 0.2, 0.3, 0.5]

    def __init__(self):
        self.trail = []          # [(x, y), ...]
        self.confs = []          # [confidence, ...]
        self.events = {}         # {trail_index: event_type}  — FAIL, RETRY, REPLAN
        self.speed = 0.2         # default 0.2x speed
        self.speed_idx = 2       # index into SPEEDS (0.2x)
        self.position = 0.0     # Fractional replay position
        self.playing = True
        self.paused = False

    def record_point(self, pos, conf):
        """Record a trail point with confidence."""
        self.trail.append((int(pos[0]), int(pos[1])))
        self.confs.append(conf)

    def record_event(self, event_type):
        """Record an event at the current trail position."""
        idx = max(0, len(self.trail) - 1)
        self.events[idx] = event_type

    def reset(self):
        """Reset replay position (but keep data)."""
        self.position = 0.0
        self.playing = True
        self.paused = False

    def set_speed(self, speed):
        """Set replay speed."""
        self.speed = clamp(speed, 0.05, 0.5)

    def cycle_speed(self, direction=1):
        """Cycle through preset speeds."""
        self.speed_idx = (self.speed_idx + direction) % len(self.SPEEDS)
        self.speed = self.SPEEDS[self.speed_idx]

    def toggle_pause(self):
        """Toggle pause/resume."""
        self.paused = not self.paused

    def seek(self, delta_points):
        """Seek forward/backward by a number of trail points."""
        if not self.trail:
            return
        self.position = clamp(self.position + delta_points, 0.0, float(len(self.trail) - 1))

    def seek_to(self, progress):
        """Seek to a specific progress value [0, 1]."""
        if not self.trail:
            return
        self.position = progress * (len(self.trail) - 1)

    def advance(self, dt):
        """Advance replay position by dt * speed. Returns True if finished."""
        if not self.trail or not self.playing:
            return True
        if self.paused:
            return False
        # Advance by speed * base_step per frame
        base_step = 3.0
        self.position += base_step * self.speed
        if self.position >= len(self.trail) - 1:
            self.position = float(len(self.trail) - 1)
            self.playing = False
            return True
        return False

    def get_interpolated_pos(self):
        """Get smoothly interpolated position at current fractional index."""
        if not self.trail:
            return (0, 0)

        idx = int(self.position)
        frac = self.position - idx

        if idx >= len(self.trail) - 1:
            return self.trail[-1]

        # Linear interpolation between adjacent points
        p1 = self.trail[idx]
        p2 = self.trail[min(idx + 1, len(self.trail) - 1)]

        ix = lerp(p1[0], p2[0], frac)
        iy = lerp(p1[1], p2[1], frac)
        return (int(ix), int(iy))

    def get_event_at(self, idx):
        """Get event type at a trail index, or None."""
        return self.events.get(idx)

    def get_conf_at(self, idx):
        """Get confidence at trail index (clamped)."""
        if not self.confs:
            return 0.5
        i = clamp(idx, 0, len(self.confs) - 1)
        return self.confs[i]

    def get_progress(self):
        """Get replay progress [0, 1]."""
        if not self.trail:
            return 0.0
        return self.position / max(len(self.trail) - 1, 1)

    @property
    def current_idx(self):
        return int(self.position)

    @property
    def total_points(self):
        return len(self.trail)
