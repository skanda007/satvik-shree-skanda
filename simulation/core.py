"""
Core simulation — DroneController and SimulationState.

NO PYGAME IMPORTS.
"""

import math
import time

import numpy as np
import cv2

from utils import euclidean_dist, clamp
from constants import (
    DRONE_SPEED, NOISE_AMPLITUDE, TRAIL_MAX_LEN,
    ARRIVAL_THRESHOLD, MAX_RETRIES, MATCH_TIMEOUT,
    K_NEIGHBORS,
    STATE_LOADING, STATE_MODE_SELECT, STATE_NODE_MARKING,
    STATE_NAVIGATING, STATE_MISSION_COMPLETE, STATE_REPLAY,
    STATE_POST_REPLAY, STATE_SETTINGS,
    SUB_MOVING, SUB_MATCHING, SUB_RETRYING, SUB_REPLANNING, SUB_COMPLETE,
    NAV_MODE_MANUAL, NAV_MODE_ASTAR,
    LOC_NORMAL, LOC_SEARCHING, LOC_LOST,
    NIGHT_TINT, REVEAL_BASE_RADIUS,
    REPLAY_EVENT_FAIL, REPLAY_EVENT_RETRY, REPLAY_EVENT_REPLAN,
    GREEN, YELLOW, RED, CYAN, WHITE, ORANGE,
)

from simulation.pathfinding import build_knn_graph, a_star, AdaptivePathPlanner
from simulation.feature import ProcessingPipeline, FeatureExtractor, PatternMatcher, VisualLocalizer
from simulation.intelligence import (
    UncertaintyHeatmap, VisionDegradation, DecisionExplainer,
    LearningMemory, FailurePrediction, ReplaySystem,
)


# ═══════════════════════════════════════════════════════════════════
# DRONE CONTROLLER
# ═══════════════════════════════════════════════════════════════════

class DroneController:
    """Smooth autonomous movement with noise and trail recording.

    GPS-Free Mode: The drone has TWO positions:
      - true position (x, y): Hidden actual position, used for camera view extraction.
      - estimated position (est_x, est_y): What the drone THINKS its position is,
        updated by the VisualLocalizer. Used for all navigation decisions.
    """

    def __init__(self, start_pos):
        # True position (hidden — simulates actual physical location)
        self.x = float(start_pos[0])
        self.y = float(start_pos[1])

        # Estimated position (what the drone believes — from visual localization)
        self.est_x = float(start_pos[0])
        self.est_y = float(start_pos[1])

        self.vx = 0.0
        self.vy = 0.0
        self.heading = 0.0
        self.trail = []          # [(x,y), ...] — uses estimated positions
        self.conf_trail = []     # [confidence, ...]

    def move_toward_estimated(self, target, speed=DRONE_SPEED):
        """Move toward target using ESTIMATED position for direction."""
        dx = target[0] - self.est_x
        dy = target[1] - self.est_y
        dist = math.sqrt(dx * dx + dy * dy)
        if dist < 1.0:
            return

        # Target approach slowdown (within 30px → gradual deceleration)
        if dist < 30.0:
            speed *= max(0.3, dist / 30.0)

        new_vx = (dx / dist) * speed + np.random.uniform(-NOISE_AMPLITUDE, NOISE_AMPLITUDE)
        new_vy = (dy / dist) * speed + np.random.uniform(-NOISE_AMPLITUDE, NOISE_AMPLITUDE)

        # Velocity smoothing to reduce zig-zag paths
        self.vx = 0.9 * self.vx + 0.1 * new_vx
        self.vy = 0.9 * self.vy + 0.1 * new_vy

        # Move TRUE position
        self.x += self.vx
        self.y += self.vy
        self.heading = math.atan2(dy, dx)

        # Trail records ESTIMATED position (what the drone sees)
        self.trail.append((int(self.est_x), int(self.est_y)))
        if len(self.trail) > TRAIL_MAX_LEN:
            self.trail.pop(0)
            self.conf_trail.pop(0)

    def update_estimated(self, est_pos):
        """Update the estimated position from the VisualLocalizer."""
        self.est_x = float(est_pos[0])
        self.est_y = float(est_pos[1])

    @property
    def true_pos(self):
        """True position — used ONLY for camera view extraction."""
        return (self.x, self.y)

    @property
    def true_ipos(self):
        return (int(self.x), int(self.y))

    @property
    def pos(self):
        """Returns ESTIMATED position — used for all navigation."""
        return (self.est_x, self.est_y)

    @property
    def ipos(self):
        """Returns ESTIMATED position as integers."""
        return (int(self.est_x), int(self.est_y))


# ═══════════════════════════════════════════════════════════════════
# SIMULATION STATE (AGGREGATED)
# ═══════════════════════════════════════════════════════════════════

class SimulationState:
    """Aggregated simulation state — the single source of truth.

    All simulation, rendering, and UI modules read from this object.
    Only the SimulationEngine and event handlers write to it.
    """

    def __init__(self):
        # --- Application state ---
        self.state = STATE_LOADING
        self.sub_state = ""

        # --- Image ---
        self.sat_rgb = None        # numpy (H,W,3) RGB display-resolution
        self.cv_display = None     # numpy (H,W,3) BGR for OpenCV (display-res)
        self.img_w = 0
        self.img_h = 0

        # --- Nodes ---
        self.nodes = {}            # {id: (x,y)}
        self.node_types = {}       # {id: "source"/"dest"/"normal"}
        self.source_id = None
        self.dest_id = None
        self.node_ctr = 0

        # --- Graph / path ---
        self.graph = {}
        self.path = []
        self.path_idx = 0
        self.blocked = set()

        # --- Features / Matching ---
        self.feat_ext = None
        self.matcher = None

        # --- Drone ---
        self.drone = None
        self.confidence = 0.0
        self.match_scores = {}
        self.match_retries = 0
        self.match_t0 = 0
        self.confirmed = []
        self.skipped = []

        # --- Visual Localizer ---
        self.localizer = None
        self.show_true_pos = False

        # --- Reveal ---
        self.reveal_mask = None
        self.dark_image = None
        self.reveal_dirty = True
        self.last_reveal_pos = None

        # --- Visual / timing ---
        self.show_grid = False
        self.edge_snap = False
        self.accurate_mode = False
        self.anim_t = 0.0
        self.flash_t = 0.0
        self.flash_col = None
        self.replan_flash = 0.0
        self.status_msg = ""
        self.status_col = (255, 255, 255)

        # --- Navigation mode ---
        self.nav_mode = NAV_MODE_ASTAR

        # --- Mission ---
        self.mission_t0 = 0
        self.mission_t1 = 0

        # --- Replay ---
        self.replay_system = ReplaySystem()
        self.replay_done = False
        self.replay_free_play = False
        self.replay_dragging_seekbar = False

        # --- Loading ---
        self.load_t0 = time.time()
        self.input_text = ""
        self.input_active = False

        # --- Hardware Acceleration Pipeline ---
        self.pipeline = ProcessingPipeline()

        # --- Adaptive Path Planner ---
        self.planner = None

        # --- Performance Monitoring ---
        self.match_time_ms = 0.0
        self.localize_time_ms = 0.0
        self.fps_history = []        # last 60 FPS values for sparkline

        # --- Advanced Intelligence Systems ---
        self.heatmap = None
        self.vision_degradation = VisionDegradation()
        self.decision_explainer = DecisionExplainer()
        self.learning_memory = LearningMemory()
        self.failure_predictor = None

        # --- Elite Demo Features ---
        self.smooth_heading = 0.0
        self.smooth_confidence = 0.0
        self.confidence_history = []
        self.conf_hist_frame = 0

        # --- Target lock animation ---
        self.target_lock_active = False
        self.target_lock_pos = (0, 0)
        self.target_lock_timer = 0.0
        self.target_lock_color = GREEN
        self.target_lock_duration = 0.5

        # --- Camera follow ---
        self.cam_x = 0.0
        self.cam_y = 0.0
        self.cam_active = False

        # --- UI feedback ---
        self.process_log = []               # [(timestamp, message, color), ...]
        self.status_banner_text = ""
        self.status_banner_color = CYAN
        self.status_banner_timer = 0.0
        self.pov_matcher_status = ""
        self.frame_time_ms = 0.0

        # --- Settings ---
        self.settings_save_msg = ""
        self.settings_save_msg_timer = 0.0

        # --- Replay zoom (Free Play) ---
        self.replay_zoom = 1.0
        self.replay_pan_x = 0.0
        self.replay_pan_y = 0.0

        # --- Fullscreen ---
        self.is_fullscreen = False

    # ---- Feedback helpers (used by all layers) ----

    def set_status(self, msg, col=(255, 255, 255)):
        self.status_msg = msg
        self.status_col = col

    def add_log(self, msg, col=(0, 255, 100)):
        """Add a message to the process flow log."""
        from constants import PROCESS_LOG_MAX
        self.process_log.append((time.time(), msg, col))
        if len(self.process_log) > PROCESS_LOG_MAX:
            self.process_log.pop(0)

    def set_banner(self, msg, col=CYAN):
        """Set the top-center status banner text."""
        from constants import STATUS_BANNER_TIME
        self.status_banner_text = msg
        self.status_banner_color = col
        self.status_banner_timer = STATUS_BANNER_TIME


# ═══════════════════════════════════════════════════════════════════
# SIMULATION ENGINE
# ═══════════════════════════════════════════════════════════════════

class SimulationEngine:
    """Drives simulation forward each frame.  No pygame dependency.

    Call `update(dt)` once per frame.  Reads and writes `self.ss`
    (a SimulationState instance).
    """

    def __init__(self, ss: SimulationState):
        self.ss = ss

    # ---- image loading (OpenCV only — no pygame surfaces) ----

    def load_cv_image(self, filepath):
        """Load satellite image — ATOMIC: all work in local vars first.

        State is committed ONLY after every step succeeds.
        Heavy modules (FeatureExtractor, VisualLocalizer, Planner)
        are NOT touched here — they are reinitialized solely by
        start_navigation() after the image is confirmed fully loaded.

        Returns (ok, message).
        """
        # ── Step 1: Read file (local only — no state mutation) ─────
        try:
            raw = cv2.imread(filepath)
            if raw is None:
                return False, "Failed to read image file"
        except Exception as e:
            return False, f"OpenCV error: {e}"

        # ── Step 2: Resize + colour convert (local only) ───────────
        oh, ow = raw.shape[:2]
        max_w, max_h = 1600, 900
        scale = min(max_w / ow, max_h / oh, 1.0)
        dw, dh = int(ow * scale), int(oh * scale)

        try:
            _disp = cv2.resize(raw, (dw, dh), interpolation=cv2.INTER_AREA)
            _rgb  = cv2.cvtColor(_disp, cv2.COLOR_BGR2RGB)
        except Exception as e:
            return False, f"Image processing failed: {e}"

        # ── Step 3: Fog-of-war arrays (local only) ─────────────────
        try:
            _dark = np.full_like(_rgb, NIGHT_TINT, dtype=np.uint8)
            _mask = np.zeros((dh, dw), dtype=np.uint8)
        except Exception as e:
            return False, f"Post-processing failed: {e}"

        # ══ ALL STEPS PASSED — ATOMIC COMMIT TO STATE ══════════════
        self.ss.cv_display  = _disp
        self.ss.sat_rgb     = _rgb
        self.ss.img_w       = dw
        self.ss.img_h       = dh
        self.ss.dark_image  = _dark
        self.ss.reveal_mask = _mask
        self.ss.reveal_dirty = True

        return True, f"Loaded {ow}x{oh} → display {dw}x{dh}"

    # ---- reveal / fog-of-war ----

    def update_reveal(self):
        """Stamp the reveal mask at the drone's TRUE position."""
        ss = self.ss
        if ss.drone is None:
            return
        r = int(REVEAL_BASE_RADIUS * (ss.img_w / 800))
        r = max(r, 40)
        true_ip = ss.drone.true_ipos
        if ss.last_reveal_pos is not None:
            cv2.line(ss.reveal_mask, ss.last_reveal_pos, true_ip, 255, r * 2)
        cv2.circle(ss.reveal_mask, true_ip, r, 255, -1)
        if ss.last_reveal_pos != true_ip:
            ss.reveal_dirty = True
        ss.last_reveal_pos = true_ip

    # ---- start navigation ----

    def start_navigation(self):
        """Initialize all navigation subsystems.

        INVARIANT: Heavy modules (FeatureExtractor, VisualLocalizer,
        Planner) are created ONLY after verifying that the satellite
        image is fully loaded.  Never partially.

        Returns True on success, False on failure.
        """
        ss = self.ss

        # ── Guard: image must be fully loaded ──────────────────────
        if ss.cv_display is None or ss.sat_rgb is None or ss.img_w == 0 or ss.img_h == 0:
            ss.set_status("No image loaded — drop a map first", RED)
            ss.set_banner("LOAD MAP FIRST", RED)
            return False

        if ss.nav_mode == NAV_MODE_MANUAL:
            ordered_ids = sorted(ss.nodes.keys())
            p = [ss.source_id]
            for nid in ordered_ids:
                if nid != ss.source_id and nid != ss.dest_id:
                    p.append(nid)
            p.append(ss.dest_id)
        else:
            ss.planner = AdaptivePathPlanner(ss.nodes, K_NEIGHBORS)
            p = ss.planner.compute_initial_path(ss.source_id, ss.dest_id)
            if p is None:
                ss.set_status("NO VALID PATH — Check node placement", RED)
                return False
            ss.graph.update(ss.planner.graph)

        # Feature extraction
        ss.feat_ext = FeatureExtractor(ss.cv_display, ss.pipeline)
        ss.feat_ext.extract_all(ss.nodes)
        ss.matcher = PatternMatcher(ss.feat_ext)

        ss.path[:] = p
        ss.path_idx = 1

        ss.drone = DroneController(ss.nodes[ss.source_id])
        ss.confidence = 1.0

        # Initialize Visual Localizer
        ss.localizer = VisualLocalizer(ss.feat_ext, ss.vision_degradation, ss.learning_memory)
        ss.localizer.initialize(ss.nodes[ss.source_id])
        ss.drone.update_estimated(ss.localizer.estimated_pos)

        # Initialize Advanced Intelligence Systems
        ss.heatmap = UncertaintyHeatmap(ss.img_w, ss.img_h)
        ss.failure_predictor = FailurePrediction(ss.img_w, ss.img_h)
        ss.failure_predictor.precompute(ss.feat_ext.gray, ss.feat_ext.orb)

        # Reset decision explainer & learning memory
        ss.decision_explainer.clear()
        ss.learning_memory.failed_regions.clear()
        ss.learning_memory._frame = 0

        ss.decision_explainer.add("Mission started — systems online", CYAN)
        ss.decision_explainer.add(f"Navigation mode: {ss.nav_mode}", WHITE)

        # Reset reveal
        ss.reveal_mask[:] = 0
        ss.reveal_dirty = True
        ss.last_reveal_pos = None

        ss.confirmed.clear()
        ss.skipped.clear()
        ss.confirmed.append(ss.source_id)

        # Reset replay system
        ss.replay_system.trail.clear()
        ss.replay_system.confs.clear()
        ss.replay_system.events.clear()
        ss.replay_system.position = 0.0

        ss.mission_t0 = time.time()
        ss.state = STATE_NAVIGATING
        ss.sub_state = SUB_MOVING

        ss.set_banner("ADAPTIVE REPLANNING ACTIVE", GREEN)
        ss.add_log(f"Processing Mode: {ss.pipeline.display_mode}", CYAN)

        return True

    # ---- per-frame update ----

    def update(self, dt):
        """Advance simulation by one frame."""
        ss = self.ss
        ss.anim_t += dt

        if ss.flash_t > 0:
            ss.flash_t -= dt
        if ss.replan_flash > 0:
            ss.replan_flash -= dt
        if ss.status_banner_timer > 0:
            ss.status_banner_timer -= dt

        # Smooth confidence interpolation
        from constants import SMOOTH_FACTOR
        from utils import lerp
        target_conf = ss.localizer.confidence if ss.localizer else ss.confidence
        ss.smooth_confidence = lerp(ss.smooth_confidence, target_conf, SMOOTH_FACTOR)

        # Smooth heading interpolation
        if ss.drone:
            target_heading = ss.drone.heading
            diff = target_heading - ss.smooth_heading
            while diff > math.pi:
                diff -= 2 * math.pi
            while diff < -math.pi:
                diff += 2 * math.pi
            ss.smooth_heading += diff * 0.1

        # Confidence history graph (sample every 3 frames)
        ss.conf_hist_frame += 1
        if ss.conf_hist_frame % 3 == 0:
            ss.confidence_history.append(ss.smooth_confidence)
            if len(ss.confidence_history) > 50:
                ss.confidence_history.pop(0)

        # Target lock animation timer
        if ss.target_lock_active:
            ss.target_lock_timer -= dt
            if ss.target_lock_timer <= 0:
                ss.target_lock_active = False

        # Camera follow
        if ss.drone and ss.cam_active:
            ss.cam_x = lerp(ss.cam_x, ss.drone.est_x - 600, 0.05)
            ss.cam_y = lerp(ss.cam_y, ss.drone.est_y - 400, 0.05)

        # Sync matcher status
        if ss.matcher:
            ss.pov_matcher_status = ss.matcher.match_stage
        elif ss.localizer:
            ss.pov_matcher_status = f"{ss.localizer.matcher_used} ACTIVE"

        # Update timing metrics
        if ss.matcher:
            ss.match_time_ms = ss.matcher.last_match_time_ms
        if ss.localizer:
            ss.localize_time_ms = ss.localizer.last_localize_time_ms

        # Settings save message timer
        if ss.settings_save_msg_timer > 0:
            ss.settings_save_msg_timer -= dt
            if ss.settings_save_msg_timer <= 0:
                ss.settings_save_msg = ""

        # Navigation logic
        if ss.state == STATE_NAVIGATING:
            self._update_navigation(dt)

    def _update_navigation(self, dt):
        """Navigation state machine — MOVING / MATCHING / RETRYING / REPLANNING."""
        ss = self.ss
        if ss.drone is None or not ss.path or ss.path_idx >= len(ss.path):
            return

        tid = ss.path[ss.path_idx]
        tpos = ss.nodes[tid]

        if ss.sub_state == SUB_MOVING:
            move_speed = ss.localizer.get_speed() if ss.localizer else DRONE_SPEED

            if ss.failure_predictor and ss.failure_predictor.warning_active:
                move_speed *= 0.7

            ss.drone.move_toward_estimated(tpos, move_speed)

            if ss.localizer:
                ss.localizer.localize(ss.drone.true_pos, dt)
                ss.drone.update_estimated(ss.localizer.estimated_pos)

            ss.drone.conf_trail.append(ss.localizer.confidence if ss.localizer else ss.confidence)
            self.update_reveal()

            loc_conf = ss.localizer.confidence if ss.localizer else ss.confidence

            if ss.heatmap:
                ss.heatmap.update(ss.drone.pos, loc_conf)

            ss.learning_memory.tick()
            ss.vision_degradation.update_auto(loc_conf, dt)

            if ss.failure_predictor and ss.drone:
                was_warning = ss.failure_predictor.warning_active
                ss.failure_predictor.check_ahead(ss.drone.pos, ss.drone.heading, loc_conf, dt)
                if ss.failure_predictor.warning_active and not was_warning:
                    ss.decision_explainer.add("\u26a0 Low feature density ahead", RED)

            # Quick recovery: nudge toward target if stuck
            if ss.localizer and ss.localizer.loc_mode != LOC_NORMAL and ss.localizer.lost_timer > 2.0:
                tdx_r = tpos[0] - ss.drone.est_x
                tdy_r = tpos[1] - ss.drone.est_y
                tdist_r = math.sqrt(tdx_r * tdx_r + tdy_r * tdy_r)
                if tdist_r > 1.0:
                    nudge = 8.0 * dt
                    nx = ss.drone.est_x + (tdx_r / tdist_r) * nudge
                    ny = ss.drone.est_y + (tdy_r / tdist_r) * nudge
                    ss.localizer.estimated_pos = (nx, ny)
                    ss.drone.update_estimated((nx, ny))

            # Decision explainer updates
            if ss.localizer:
                if ss.localizer.loc_mode == LOC_SEARCHING and ss.localizer.frame_counter % 30 == 0:
                    ss.decision_explainer.add("Low confidence \u2192 expanding search", YELLOW)
                elif ss.localizer.loc_mode == LOC_LOST and ss.localizer.frame_counter % 30 == 0:
                    ss.decision_explainer.add("Position lost \u2192 wide search active", RED)
                if ss.localizer.matcher_used == "SIFT" and ss.localizer.frame_counter % 20 == 0:
                    ss.decision_explainer.add("ORB weak \u2192 switching to SIFT", YELLOW)

            # Arrival check
            est_dist = euclidean_dist(ss.drone.pos, tpos)
            if est_dist < ARRIVAL_THRESHOLD:
                ss.sub_state = SUB_MATCHING
                ss.match_retries = 0
                ss.match_t0 = time.time()
                ss.add_log(f"ARRIVED Node {tid} \u2014 MATCHING", CYAN)
                ss.set_banner(f"NODE {tid} \u2014 PATTERN MATCHING", CYAN)
                ss.decision_explainer.add(f"Arrived at Node {tid} \u2192 matching", CYAN)

            # Check if localizer says we're lost too long → replan
            if ss.localizer and ss.localizer.should_replan():
                ss.flash_t = 1.0
                ss.flash_col = YELLOW
                ss.sub_state = SUB_REPLANNING
                ss.replan_flash = 2.0
                ss.set_status("LOCALIZATION LOST \u2014 Adaptive Replanning...", RED)
                ss.set_banner("ADAPTIVE REPLANNING ACTIVE", RED)
                ss.add_log("LOCALIZATION LOST", RED)
                ss.decision_explainer.add("Localization lost \u2192 replanning", RED)
                ss.replay_system.record_event(REPLAY_EVENT_REPLAN)

        elif ss.sub_state == SUB_MATCHING:
            try:
                c, ms, sc = ss.matcher.match(ss.drone.true_pos, tid, tpos, ss.accurate_mode)
                ss.confidence = c
                ss.match_scores = sc
            except Exception:
                ss.confidence = 0.0
                ms = "FAIL"

            if ms == "CONFIRMED":
                ss.confirmed.append(tid)
                ss.path_idx += 1
                ss.add_log(f"Node {tid} CONFIRMED ({ss.confidence*100:.0f}%)", GREEN)
                ss.set_banner(f"NODE {tid} CONFIRMED", GREEN)
                ss.decision_explainer.add(f"Node {tid} confirmed", GREEN)
                ss.target_lock_active = True
                ss.target_lock_pos = tpos
                ss.target_lock_timer = ss.target_lock_duration
                ss.target_lock_color = GREEN

                if ss.matcher and ss.matcher.ransac_inlier_pct > 0.5:
                    ss.decision_explainer.add("RANSAC verification passed", GREEN)

                if ss.path_idx >= len(ss.path):
                    ss.state = STATE_MISSION_COMPLETE
                    ss.mission_t1 = time.time()
                    ss.sub_state = SUB_COMPLETE
                    ss.set_banner("MISSION COMPLETE", GREEN)
                    ss.add_log("MISSION COMPLETE", GREEN)
                    ss.decision_explainer.add("Mission complete!", GREEN)
                else:
                    # Adaptive Path Refinement
                    loc_conf_now = ss.localizer.confidence if ss.localizer else ss.confidence
                    if loc_conf_now > 0.6 and ss.path_idx + 1 < len(ss.path):
                        next_nid = ss.path[ss.path_idx]
                        next_next_nid = ss.path[ss.path_idx + 1]
                        if next_nid in ss.nodes and next_next_nid in ss.nodes:
                            d_direct = euclidean_dist(ss.drone.pos, ss.nodes[next_next_nid])
                            d_via = (euclidean_dist(ss.drone.pos, ss.nodes[next_nid]) +
                                     euclidean_dist(ss.nodes[next_nid], ss.nodes[next_next_nid]))
                            if d_direct < d_via * 0.8 and d_direct < 200:
                                ss.confirmed.append(next_nid)
                                ss.path_idx += 1
                                ss.decision_explainer.add(f"Path refined: skipped Node {next_nid}", CYAN)
                                ss.add_log(f"SKIP Node {next_nid} (refined)", CYAN)
                    ss.sub_state = SUB_MOVING

            elif ms == "RETRY":
                ss.match_retries += 1
                ss.decision_explainer.add(f"Match failed \u2192 retry #{ss.match_retries}", YELLOW)
                ss.replay_system.record_event(REPLAY_EVENT_RETRY)
                if ss.match_retries >= MAX_RETRIES or (time.time() - ss.match_t0) > MATCH_TIMEOUT:
                    ss.skipped.append(tid)
                    ss.blocked.add(tid)
                    ss.flash_t = 1.0
                    ss.flash_col = RED
                    ss.sub_state = SUB_REPLANNING
                    ss.replan_flash = 2.0
                    ss.target_lock_active = True
                    ss.target_lock_pos = tpos
                    ss.target_lock_timer = ss.target_lock_duration
                    ss.target_lock_color = RED
                    ss.replay_system.record_event(REPLAY_EVENT_FAIL)
                    ss.learning_memory.record_failure(tpos)
                    ss.decision_explainer.add("Learning: region penalized", ORANGE)
                else:
                    ss.sub_state = SUB_RETRYING

            elif ms == "FAIL":
                ss.match_retries += 1
                ss.decision_explainer.add(f"Match FAIL at Node {tid}", RED)
                ss.replay_system.record_event(REPLAY_EVENT_FAIL)
                if ss.match_retries >= MAX_RETRIES:
                    ss.skipped.append(tid)
                    ss.blocked.add(tid)
                    ss.flash_t = 1.0
                    ss.flash_col = RED
                    ss.sub_state = SUB_REPLANNING
                    ss.replan_flash = 2.0
                    ss.learning_memory.record_failure(tpos)
                    ss.decision_explainer.add("Learning: region penalized", ORANGE)
                else:
                    ss.sub_state = SUB_RETRYING

        elif ss.sub_state == SUB_RETRYING:
            ss.sub_state = SUB_MATCHING

        elif ss.sub_state == SUB_REPLANNING:
            if ss.localizer:
                ss.localizer.lost_timer = 0.0
                ss.localizer.loc_mode = LOC_SEARCHING

            ss.replay_system.record_event(REPLAY_EVENT_REPLAN)
            ss.decision_explainer.add("Adaptive replanning triggered", YELLOW)

            if ss.planner:
                if tid in ss.blocked:
                    ss.planner.update_blocked(tid)
                cur_node = ss.path[max(0, ss.path_idx - 1)]
                np2 = ss.planner.replan_from(cur_node, ss.dest_id)

                if np2 is None:
                    ss.set_status("NO PATH AVAILABLE — Mission Failed", RED)
                    ss.state = STATE_MISSION_COMPLETE
                    ss.mission_t1 = time.time()
                    ss.sub_state = SUB_COMPLETE
                    ss.decision_explainer.add("No path available", RED)
                else:
                    ss.path[:] = np2
                    ss.path_idx = 1
                    ss.sub_state = SUB_MOVING
                    ss.set_status("Adaptive replan successful", GREEN)
                    ss.set_banner("ADAPTIVE REPLANNING ACTIVE", GREEN)
                    ss.add_log(f"ADAPTIVE REPLAN #{ss.planner.replan_count}", GREEN)
                    ss.decision_explainer.add(f"Replan #{ss.planner.replan_count} success", GREEN)
                    ss.replan_flash = 1.5
            else:
                # Fallback: full rebuild (manual mode or no planner)
                node_pos = {nid: ss.nodes[nid] for nid in ss.nodes}
                g2 = build_knn_graph(node_pos, K_NEIGHBORS, ss.blocked)
                cur_node = ss.path[max(0, ss.path_idx - 1)]
                np2 = a_star(g2, cur_node, ss.dest_id, ss.nodes)

                if np2 is None:
                    ss.set_status("NO PATH AVAILABLE — Mission Failed", RED)
                    ss.state = STATE_MISSION_COMPLETE
                    ss.mission_t1 = time.time()
                    ss.sub_state = SUB_COMPLETE
                else:
                    ss.path[:] = np2
                    ss.path_idx = 1
                    ss.sub_state = SUB_MOVING
                    ss.set_status("Replanned successfully", GREEN)
                    ss.set_banner("ROUTE REPLANNED", GREEN)
                    ss.add_log("REPLAN SUCCESS — new path", GREEN)
                    ss.replan_flash = 0.5

        # Record replay every few frames
        if ss.drone and len(ss.drone.trail) % 4 == 0:
            ss.replay_system.record_point(
                ss.drone.ipos,
                ss.localizer.confidence if ss.localizer else ss.confidence
            )
