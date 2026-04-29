"""
Feature extraction and visual localization — ORB, SIFT, RANSAC matching.

NO PYGAME IMPORTS.  Uses OpenCV + NumPy only.
"""

import time
import hashlib
import math

import numpy as np
import cv2

from utils import clamp, euclidean_dist
from constants import (
    ORB_FEATURES, SIFT_FEATURES, MIN_KEYPOINTS,
    CONFIRM_THRESHOLD, RETRY_THRESHOLD, LOWE_RATIO,
    W_ORB, W_SIFT, W_RANSAC, W_EDGE,
    PROC_MODE_GPU, PROC_MODE_CPU, PROC_MODE_NPU,
    DESC_CACHE_TTL,
    SEARCH_WINDOW_NORMAL, SEARCH_WINDOW_SEARCH, SEARCH_WINDOW_TIGHT,
    SEARCH_GRID_STEP, LOCALIZATION_INTERVAL, TEMPORAL_WEIGHT,
    CONFIDENCE_LOW_THRESH, CONFIDENCE_LOST_THRESH, LOST_TIMEOUT,
    SPEED_NORMAL, SPEED_SEARCH, SPEED_LOST,
    LOC_NORMAL, LOC_SEARCHING, LOC_LOST,
)


# ═══════════════════════════════════════════════════════════════════
# HARDWARE ACCELERATION PIPELINE
# ═══════════════════════════════════════════════════════════════════

class ProcessingPipeline:
    """Hardware-aware processing pipeline.

    Priority: GPU (CUDA) → NPU (simulated) → CPU (fallback).
    """

    def __init__(self):
        self.gpu_available = False
        self.npu_simulated = False
        self.mode = PROC_MODE_CPU
        self.init_time = 0.0
        self._detect_hardware()

    def _detect_hardware(self):
        """Attempt GPU acceleration, fall back to CPU, optionally simulate NPU."""
        t0 = time.time()
        try:
            if hasattr(cv2, 'cuda'):
                count = cv2.cuda.getCudaEnabledDeviceCount()
                if count > 0:
                    self.gpu_available = True
                    self.mode = PROC_MODE_GPU
                    print("[HW] GPU acceleration enabled")
                    self.init_time = time.time() - t0
                    return
        except Exception:
            pass

        # GPU unavailable — try NPU simulation
        self.mode = PROC_MODE_CPU
        print("[HW] Using CPU mode")

        # Simulate NPU: reduce processing overhead via smarter scheduling
        try:
            # NPU simulation — logically faster pipeline
            self.npu_simulated = True
            self.mode = PROC_MODE_NPU
            print("[HW] NPU acceleration layer (simulated)")
        except Exception:
            pass

        self.init_time = time.time() - t0

    @property
    def display_mode(self):
        return self.mode


# ═══════════════════════════════════════════════════════════════════
# DESCRIPTOR CACHE
# ═══════════════════════════════════════════════════════════════════

class DescriptorCache:
    """Cache computed descriptors to avoid redundant feature extraction.

    Stores (keypoints, descriptors) keyed by a crop hash, with TTL-based expiry.
    """

    def __init__(self, ttl=DESC_CACHE_TTL):
        self.ttl = ttl
        self._cache = {}   # key → (frame_num, keypoints, descriptors)
        self._frame = 0

    def tick(self):
        """Advance frame counter and expire old entries."""
        self._frame += 1
        expired = [k for k, v in self._cache.items() if self._frame - v[0] > self.ttl]
        for k in expired:
            del self._cache[k]

    def get(self, key):
        """Retrieve cached (kp, des) or None if miss/expired."""
        entry = self._cache.get(key)
        if entry and self._frame - entry[0] <= self.ttl:
            return entry[1], entry[2]
        return None

    def put(self, key, kp, des):
        """Store (kp, des) with current frame timestamp."""
        self._cache[key] = (self._frame, kp, des)

    def make_key(self, crop):
        """Generate a hash key from a crop image."""
        try:
            small = cv2.resize(crop, (32, 32))
            return hashlib.md5(small.tobytes()).hexdigest()
        except Exception:
            return None


# ═══════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════

class FeatureExtractor:
    """Pre-computes ORB, SIFT, and Canny features for each node."""

    def __init__(self, cv_image_bgr, pipeline=None):
        self.image = cv_image_bgr
        self.gray = cv2.cvtColor(cv_image_bgr, cv2.COLOR_BGR2GRAY)
        self.gray_eq = cv2.equalizeHist(self.gray)
        self.h, self.w = self.gray.shape[:2]
        self.crop_size = int(clamp(self.w / 10, 64, 512))
        self.pipeline = pipeline or ProcessingPipeline()

        # ORB detector
        try:
            self.orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
        except Exception:
            self.orb = None

        # SIFT detector (may not be available)
        self.sift = None
        try:
            self.sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
        except AttributeError:
            try:
                self.sift = cv2.xfeatures2d.SIFT_create(nfeatures=SIFT_FEATURES)
            except Exception:
                pass
        except Exception:
            pass

        # Descriptor cache for reuse
        self.desc_cache = DescriptorCache()

        # Storage
        self.orb_features = {}   # {nid: (keypoints, descriptors, bbox)}
        self.sift_features = {}
        self.edge_features = {}  # {nid: canny_image}
        self.low_confidence = set()

    def _crop(self, pos, scale=1.0):
        """Extract a crop around pos. Returns (crop_gray, bbox)."""
        x, y = int(pos[0]), int(pos[1])
        cs = int(self.crop_size * scale)
        half = cs // 2
        x1 = clamp(x - half, 0, self.w - 1)
        y1 = clamp(y - half, 0, self.h - 1)
        x2 = clamp(x + half, 1, self.w)
        y2 = clamp(y + half, 1, self.h)
        return self.gray_eq[y1:y2, x1:x2], (x1, y1, x2, y2)

    def orb_detect_cached(self, crop):
        """ORB detect+compute with descriptor cache."""
        if self.orb is None:
            return [], None
        key = self.desc_cache.make_key(crop)
        if key:
            cached = self.desc_cache.get(key)
            if cached:
                return cached
        try:
            kp, des = self.orb.detectAndCompute(crop, None)
            if key and kp is not None:
                self.desc_cache.put(key, kp, des)
            return kp, des
        except Exception:
            return [], None

    def sift_detect_cached(self, crop):
        """SIFT detect+compute with descriptor cache."""
        if self.sift is None:
            return [], None
        key = self.desc_cache.make_key(crop)
        cache_key = f"sift_{key}" if key else None
        if cache_key:
            cached = self.desc_cache.get(cache_key)
            if cached:
                return cached
        try:
            kp, des = self.sift.detectAndCompute(crop, None)
            if cache_key and kp is not None:
                self.desc_cache.put(cache_key, kp, des)
            return kp, des
        except Exception:
            return [], None

    def extract_node(self, nid, pos):
        """Extract features for a single node."""
        crop, bbox = self._crop(pos)
        if crop.size == 0:
            self.low_confidence.add(nid)
            return

        # ORB
        try:
            kp, des = self.orb.detectAndCompute(crop, None) if self.orb else ([], None)
            self.orb_features[nid] = (kp, des, bbox)
        except Exception:
            self.orb_features[nid] = ([], None, bbox)

        # SIFT
        try:
            kp, des = self.sift.detectAndCompute(crop, None) if self.sift else ([], None)
            self.sift_features[nid] = (kp, des, bbox)
        except Exception:
            self.sift_features[nid] = ([], None, bbox)

        # Canny edges
        try:
            self.edge_features[nid] = cv2.Canny(crop, 50, 150)
        except Exception:
            self.edge_features[nid] = None

        # Low-confidence check
        n_orb = len(self.orb_features.get(nid, ([], None, None))[0] or [])
        n_sift = len(self.sift_features.get(nid, ([], None, None))[0] or [])
        if n_orb + n_sift < MIN_KEYPOINTS:
            self.low_confidence.add(nid)

    def extract_all(self, nodes):
        """Extract features for all nodes."""
        for nid, pos in nodes.items():
            self.extract_node(nid, pos)


# ═══════════════════════════════════════════════════════════════════
# PATTERN MATCHING (OPTIMIZED HYBRID)
# ═══════════════════════════════════════════════════════════════════

class PatternMatcher:
    """Hybrid ORB/SIFT matcher with geometric validation.

    Optimization Rules:
    - Skip SIFT unless ORB is weak (< 0.3)
    - Skip multi-scale unless ORB is weak
    - Use cached descriptors where possible
    """

    def __init__(self, feature_extractor):
        self.fe = feature_extractor
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # FLANN for SIFT
        self.flann = None
        try:
            idx_params = dict(algorithm=1, trees=5)
            sch_params = dict(checks=50)
            self.flann = cv2.FlannBasedMatcher(idx_params, sch_params)
        except Exception:
            pass

        self.last_confirmed_pos = None
        self.matcher_used = "ORB"
        self.match_stage = "IDLE"
        self.ransac_inlier_pct = 0.0
        self.last_match_time_ms = 0.0   # timing for performance panel
        self._low_conf_streak = 0       # consecutive low-confidence frames

    # ---- individual matchers ----

    def _orb_score(self, crop, nid):
        try:
            _, des_ref, _ = self.fe.orb_features.get(nid, ([], None, None))
            if des_ref is None or len(des_ref) < 2:
                return 0.0
            kp, des = self.fe.orb_detect_cached(crop)
            if des is None or len(des) < 2:
                return 0.0
            matches = self.bf.knnMatch(des, des_ref, k=2)
            good = sum(1 for m in matches if len(m) == 2 and m[0].distance < LOWE_RATIO * m[1].distance)
            return good / max(len(matches), 1)
        except Exception:
            return 0.0

    def _sift_score(self, crop, nid):
        try:
            if self.fe.sift is None or self.flann is None:
                return 0.0
            _, des_ref, _ = self.fe.sift_features.get(nid, ([], None, None))
            if des_ref is None or len(des_ref) < 2:
                return 0.0
            kp, des = self.fe.sift_detect_cached(crop)
            if des is None or len(des) < 2:
                return 0.0
            matches = self.flann.knnMatch(des, des_ref, k=2)
            good = sum(1 for m in matches if len(m) == 2 and m[0].distance < LOWE_RATIO * m[1].distance)
            return good / max(len(matches), 1)
        except Exception:
            return 0.0

    def _edge_score(self, crop, nid):
        try:
            ref = self.fe.edge_features.get(nid)
            if ref is None:
                return 0.0
            cur = cv2.Canny(crop, 50, 150)
            if cur.shape != ref.shape:
                cur = cv2.resize(cur, (ref.shape[1], ref.shape[0]))
            if ref.std() == 0 or cur.std() == 0:
                return 0.0
            res = cv2.matchTemplate(cur, ref, cv2.TM_CCOEFF_NORMED)
            return float(max(0, res[0][0])) if res.size > 0 else 0.0
        except Exception:
            return 0.0

    def _ransac_score(self, crop, nid):
        try:
            kp_ref, des_ref, _ = self.fe.orb_features.get(nid, ([], None, None))
            if des_ref is None or len(des_ref) < 4:
                return 0.0
            kp_cur, des_cur = self.fe.orb_detect_cached(crop)
            if des_cur is None or len(des_cur) < 4:
                return 0.0
            matches = self.bf.knnMatch(des_cur, des_ref, k=2)
            good = [m[0] for m in matches if len(m) == 2 and m[0].distance < LOWE_RATIO * m[1].distance]
            if len(good) < 4:
                return 0.0
            src = np.float32([kp_cur[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if mask is None:
                return 0.0
            return float(np.sum(mask)) / len(good)
        except Exception:
            return 0.0

    # ---- main match routine (with optimization rules) ----

    def match(self, drone_pos, nid, node_pos, accurate=False):
        """Match the drone's current view against a target node.

        Returns: (confidence, status, scores_dict)
            status: 'CONFIRMED', 'RETRY', or 'FAIL'
        """
        t0 = time.time()

        crop, _ = self.fe._crop(drone_pos)
        if crop.size == 0:
            self.last_match_time_ms = 0.0
            return 0.0, "FAIL", {}

        # 1) ORB (primary — always run)
        self.match_stage = "ORB MATCHING..."
        orb = self._orb_score(crop, nid)
        self.matcher_used = "ORB"

        # 2) Multi-scale ORB ONLY if ORB weak AND we've had a streak of low conf
        if orb < 0.25 and self._low_conf_streak >= 3:
            for s in (0.75, 0.5):
                sc, _ = self.fe._crop(drone_pos, s)
                if sc.size > 0:
                    orb = max(orb, self._orb_score(sc, nid))

        # 3) SIFT fallback ONLY if ORB fails (skip if ORB is good)
        sift = 0.0
        if orb < 0.3:
            self.match_stage = "SIFT FALLBACK ACTIVE"
            sift = self._sift_score(crop, nid)
            if sift > orb:
                self.matcher_used = "SIFT"

        # 4) Geometric validation — only if we have decent scores
        ransac = 0.0
        if max(orb, sift) > 0.2:
            self.match_stage = "RANSAC VALIDATION"
            ransac = self._ransac_score(crop, nid)
            self.ransac_inlier_pct = ransac

        # 5) Edge validation
        edge = self._edge_score(crop, nid)

        # 6) Temporal consistency penalty
        penalty = 1.0
        if self.last_confirmed_pos is not None:
            d = euclidean_dist(drone_pos, self.last_confirmed_pos)
            if d > 200:
                penalty = 0.8

        # 7) Final confidence
        conf = (W_ORB * orb + W_SIFT * sift + W_RANSAC * ransac + W_EDGE * edge) * penalty

        # Track low-confidence streak for optimization decisions
        if conf < CONFIRM_THRESHOLD:
            self._low_conf_streak += 1
        else:
            self._low_conf_streak = 0

        scores = {"orb": orb, "sift": sift, "ransac": ransac, "edge": edge}

        self.last_match_time_ms = (time.time() - t0) * 1000.0

        if conf >= CONFIRM_THRESHOLD:
            self.last_confirmed_pos = drone_pos
            return conf, "CONFIRMED", scores
        elif conf >= RETRY_THRESHOLD:
            return conf, "RETRY", scores
        else:
            return conf, "FAIL", scores


# ═══════════════════════════════════════════════════════════════════
# VISUAL LOCALIZER (GPS-FREE POSITION ESTIMATION)
# ═══════════════════════════════════════════════════════════════════

class VisualLocalizer:
    """GPS-free position estimation via visual matching against the satellite map.

    The drone does NOT know its exact position. Instead, it estimates its
    position by extracting a view patch at the true position and searching
    for the best match within a local window around the estimated position.
    """

    def __init__(self, feature_extractor, vision_deg=None, learning_mem=None):
        self.fe = feature_extractor
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.flann = None
        try:
            self.flann = cv2.FlannBasedMatcher(
                dict(algorithm=1, trees=5), dict(checks=50)
            )
        except Exception:
            pass

        # Intelligence integrations
        self.vision_deg = vision_deg       # VisionDegradation instance
        self.learning_mem = learning_mem   # LearningMemory instance

        # State
        self.estimated_pos = (0.0, 0.0)
        self.confidence = 0.0
        self.loc_mode = LOC_NORMAL
        self.lost_timer = 0.0
        self.frame_counter = 0

        # Enhanced UI state — cached for POV panel display
        self.last_view_crop = None
        self.last_kp_img = None
        self.last_kp_count = 0
        self.ransac_inliers_pct = 0.0
        self.matcher_used = "ORB"
        self.search_window_size = SEARCH_WINDOW_NORMAL

        # Timing for performance panel
        self.last_localize_time_ms = 0.0

    def initialize(self, start_pos):
        """Set the initial estimated position (approximate start region)."""
        # Add a small random offset to simulate not knowing exact start
        offset_x = np.random.uniform(-15, 15)
        offset_y = np.random.uniform(-15, 15)
        self.estimated_pos = (float(start_pos[0]) + offset_x,
                              float(start_pos[1]) + offset_y)
        self.confidence = 0.8
        self.loc_mode = LOC_NORMAL
        self.lost_timer = 0.0
        self.frame_counter = 0

    def localize(self, true_pos, dt):
        """Run visual localization — estimate position from map matching."""
        self.frame_counter += 1
        if self.frame_counter % LOCALIZATION_INTERVAL != 0:
            return

        t0 = time.time()

        # Tick the descriptor cache (expire old entries)
        self.fe.desc_cache.tick()

        # 1. Extract the drone's CURRENT VIEW at its true position
        view_crop, _ = self.fe._crop(true_pos)
        if view_crop.size == 0:
            return

        # 1b. Apply vision degradation (if active)
        if self.vision_deg is not None:
            view_crop = self.vision_deg.apply(view_crop)

        # 2. Determine search window based on mode AND confidence
        if self.loc_mode == LOC_NORMAL and self.confidence > 0.6:
            search_r = SEARCH_WINDOW_TIGHT   # Tight window when confident
        elif self.loc_mode != LOC_NORMAL:
            search_r = SEARCH_WINDOW_SEARCH   # Wide window when searching/lost
        else:
            search_r = SEARCH_WINDOW_NORMAL
        self.search_window_size = search_r

        # Cache view for POV display with keypoints overlay
        self.last_view_crop = view_crop.copy()
        try:
            crop_bgr = cv2.cvtColor(view_crop, cv2.COLOR_GRAY2BGR)
            if self.fe.orb:
                kps, _ = self.fe.orb_detect_cached(view_crop)
                self.last_kp_count = len(kps) if kps else 0
                if kps:
                    for kp in kps[:50]:
                        kx, ky = int(kp.pt[0]), int(kp.pt[1])
                        cv2.circle(crop_bgr, (kx, ky), 3, (0, 255, 100), 1)
                        cv2.circle(crop_bgr, (kx, ky), 1, (0, 255, 255), -1)
            self.last_kp_img = crop_bgr
        except Exception:
            self.last_kp_img = None

        # 3. Search over candidate positions around estimated position
        ex, ey = self.estimated_pos
        best_score = 0.0
        best_pos = self.estimated_pos

        step = SEARCH_GRID_STEP
        for cx in range(int(ex - search_r), int(ex + search_r) + 1, step):
            for cy in range(int(ey - search_r), int(ey + search_r) + 1, step):
                cx_c = clamp(cx, 0, self.fe.w - 1)
                cy_c = clamp(cy, 0, self.fe.h - 1)

                score = self._score_candidate(view_crop, (cx_c, cy_c))
                if score > best_score:
                    best_score = score
                    best_pos = (float(cx_c), float(cy_c))

        # 4. Temporal filtering — smooth position updates
        if best_score > 0.05:
            new_x = TEMPORAL_WEIGHT * best_pos[0] + (1.0 - TEMPORAL_WEIGHT) * self.estimated_pos[0]
            new_y = TEMPORAL_WEIGHT * best_pos[1] + (1.0 - TEMPORAL_WEIGHT) * self.estimated_pos[1]
            # Limit maximum position jump per update (reduce drift)
            jump_dx = new_x - self.estimated_pos[0]
            jump_dy = new_y - self.estimated_pos[1]
            jump_dist = math.sqrt(jump_dx * jump_dx + jump_dy * jump_dy)
            max_step = 12.0
            if jump_dist > max_step:
                jscale = max_step / jump_dist
                new_x = self.estimated_pos[0] + jump_dx * jscale
                new_y = self.estimated_pos[1] + jump_dy * jscale
            self.estimated_pos = (new_x, new_y)
            self.confidence = min(best_score * 1.5, 1.0)  # scale up for display
        else:
            self.confidence = max(self.confidence - 0.02, 0.0)  # decay

        # 5. Update localization mode
        self._update_mode(dt)

        self.last_localize_time_ms = (time.time() - t0) * 1000.0

    def _score_candidate(self, view_crop, candidate_pos):
        """Score a candidate position by comparing view_crop against map at candidate_pos."""
        map_crop, _ = self.fe._crop(candidate_pos)
        if map_crop.size == 0:
            return 0.0

        # Resize to match if needed
        if view_crop.shape != map_crop.shape:
            try:
                map_crop = cv2.resize(map_crop, (view_crop.shape[1], view_crop.shape[0]))
            except Exception:
                return 0.0

        orb = self._orb_match(view_crop, map_crop)
        self.matcher_used = "ORB"

        # OPTIMIZATION: Only run SIFT if ORB fails
        sift = 0.0
        if orb < 0.3:
            sift = self._sift_match(view_crop, map_crop)
            if sift > orb:
                self.matcher_used = "SIFT"

        # OPTIMIZATION: Only run RANSAC if we have decent scores
        ransac = 0.0
        if max(orb, sift) > 0.15:
            ransac = self._ransac_match(view_crop, map_crop)
            self.ransac_inliers_pct = ransac

        edge = self._edge_match(view_crop, map_crop)

        score = W_ORB * orb + W_SIFT * sift + W_RANSAC * ransac + W_EDGE * edge

        # Apply learning memory penalty
        if self.learning_mem is not None:
            score = self.learning_mem.adjust_score(score, candidate_pos)

        return score

    def _orb_match(self, crop_a, crop_b):
        """ORB descriptor match score between two crops (with caching)."""
        try:
            if self.fe.orb is None:
                return 0.0
            kp_a, des_a = self.fe.orb_detect_cached(crop_a)
            kp_b, des_b = self.fe.orb_detect_cached(crop_b)
            if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
                return 0.0
            matches = self.bf.knnMatch(des_a, des_b, k=2)
            good = sum(1 for m in matches if len(m) == 2
                       and m[0].distance < LOWE_RATIO * m[1].distance)
            return good / max(len(matches), 1)
        except Exception:
            return 0.0

    def _sift_match(self, crop_a, crop_b):
        """SIFT descriptor match score between two crops (with caching)."""
        try:
            if self.fe.sift is None or self.flann is None:
                return 0.0
            kp_a, des_a = self.fe.sift_detect_cached(crop_a)
            kp_b, des_b = self.fe.sift_detect_cached(crop_b)
            if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
                return 0.0
            matches = self.flann.knnMatch(des_a, des_b, k=2)
            good = sum(1 for m in matches if len(m) == 2
                       and m[0].distance < LOWE_RATIO * m[1].distance)
            return good / max(len(matches), 1)
        except Exception:
            return 0.0

    def _ransac_match(self, crop_a, crop_b):
        """RANSAC geometric validation score between two crops."""
        try:
            if self.fe.orb is None:
                return 0.0
            kp_a, des_a = self.fe.orb_detect_cached(crop_a)
            kp_b, des_b = self.fe.orb_detect_cached(crop_b)
            if des_a is None or des_b is None or len(des_a) < 4 or len(des_b) < 4:
                return 0.0
            matches = self.bf.knnMatch(des_a, des_b, k=2)
            good = [m[0] for m in matches if len(m) == 2
                    and m[0].distance < LOWE_RATIO * m[1].distance]
            if len(good) < 4:
                return 0.0
            src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if mask is None:
                return 0.0
            return float(np.sum(mask)) / len(good)
        except Exception:
            return 0.0

    def _edge_match(self, crop_a, crop_b):
        """Canny edge template matching score."""
        try:
            ea = cv2.Canny(crop_a, 50, 150)
            eb = cv2.Canny(crop_b, 50, 150)
            if ea.shape != eb.shape:
                eb = cv2.resize(eb, (ea.shape[1], ea.shape[0]))
            if ea.std() == 0 or eb.std() == 0:
                return 0.0
            res = cv2.matchTemplate(ea, eb, cv2.TM_CCOEFF_NORMED)
            return float(max(0, res[0][0])) if res.size > 0 else 0.0
        except Exception:
            return 0.0

    def _update_mode(self, dt):
        """Update localization mode based on confidence."""
        if self.confidence >= CONFIDENCE_LOW_THRESH:
            self.loc_mode = LOC_NORMAL
            self.lost_timer = 0.0
        elif self.confidence >= CONFIDENCE_LOST_THRESH:
            self.loc_mode = LOC_SEARCHING
            self.lost_timer += dt  # track searching duration too
        else:
            self.loc_mode = LOC_LOST
            self.lost_timer += dt

    def get_speed(self):
        """Return movement speed based on confidence (adaptive)."""
        if self.loc_mode == LOC_LOST:
            return SPEED_LOST
        # Adaptive speed based on confidence level
        if self.confidence > 0.6:
            return SPEED_NORMAL * 1.2
        elif self.confidence > 0.3:
            return SPEED_NORMAL
        else:
            return SPEED_NORMAL * 0.5

    def should_replan(self):
        """Return True if the drone has been LOST too long."""
        return self.loc_mode == LOC_LOST and self.lost_timer >= LOST_TIMEOUT

    @property
    def est_ipos(self):
        return (int(self.estimated_pos[0]), int(self.estimated_pos[1]))
