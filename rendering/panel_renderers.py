"""
Panel renderers — stateless render functions, one per panel type.

Each function takes a surface (UIBox internal), SimulationState (read-only),
and fonts dict.  No layout logic here — just drawing.
"""

import math
import time

import pygame
import cv2
import numpy as np

from utils import clamp, confidence_color, pulse
from constants import (
    BLACK, WHITE, GRAY, DARK_GRAY, GREEN, DARK_GREEN, RED, DARK_RED,
    CYAN, DARK_CYAN, YELLOW, ORANGE, BLUE, AMBER,
    PANEL_BG, PROC_MODE_GPU, PROC_MODE_NPU,
    LOC_NORMAL, LOC_SEARCHING,
)


# ═══════════════════════════════════════════════════════════════════
# COMMON UI HELPERS
# ═══════════════════════════════════════════════════════════════════

def draw_corner_brackets(surface, rect_tuple, color, size=10, width=1):
    """Draw chamfered corner brackets on a rect (military HUD style)."""
    x, y, w, h = rect_tuple
    s = size
    # Top-left
    pygame.draw.line(surface, color, (x, y + s), (x, y), width)
    pygame.draw.line(surface, color, (x, y), (x + s, y), width)
    # Top-right
    pygame.draw.line(surface, color, (x + w - s, y), (x + w, y), width)
    pygame.draw.line(surface, color, (x + w, y), (x + w, y + s), width)
    # Bottom-left
    pygame.draw.line(surface, color, (x, y + h - s), (x, y + h), width)
    pygame.draw.line(surface, color, (x, y + h), (x + s, y + h), width)
    # Bottom-right
    pygame.draw.line(surface, color, (x + w - s, y + h), (x + w, y + h), width)
    pygame.draw.line(surface, color, (x + w, y + h - s), (x + w, y + h), width)


def draw_progress_bar(surface, x, y, w, h, value, color, bg=(30, 30, 50)):
    """Draw a horizontal progress bar."""
    value = clamp(value, 0.0, 1.0)
    pygame.draw.rect(surface, bg, (x, y, w, h))
    fill_w = int(w * value)
    if fill_w > 0:
        pygame.draw.rect(surface, color, (x, y, fill_w, h))
    pygame.draw.rect(surface, DARK_CYAN, (x, y, w, h), 1)


def panel_background(surface, alpha=180):
    """Fill a surface with the standard panel translucent background."""
    bg = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    bg.fill((*PANEL_BG, alpha))
    surface.blit(bg, (0, 0))


def panel_border(surface, color=DARK_CYAN, width=1, brackets=True, bracket_size=8):
    """Draw standard panel border with optional corner brackets."""
    w, h = surface.get_size()
    pygame.draw.rect(surface, color, (0, 0, w, h), width)
    if brackets:
        draw_corner_brackets(surface, (0, 0, w - 1, h - 1), color, bracket_size, width)


# ═══════════════════════════════════════════════════════════════════
# POV PANEL (DRONE CAMERA FEED)
# ═══════════════════════════════════════════════════════════════════

def render_pov_panel(surface, ss, fonts):
    """Render the drone's POV camera feed with keypoint overlay."""
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    panel_background(surface)

    # Title
    surface.blit(f_hud.render("DRONE POV — VISUAL MATCH", True, CYAN), (6, 2))
    pygame.draw.line(surface, DARK_CYAN, (5, 16), (pw - 5, 16), 1)

    # POV image area
    pov_y = 20
    pov_h = ph - 55

    # Get the latest keypoint image from localizer
    kp_img = None
    if ss.localizer and ss.localizer.last_kp_img is not None:
        kp_img = ss.localizer.last_kp_img
    elif ss.matcher and hasattr(ss.matcher, 'fe') and ss.drone:
        # Fallback: direct crop
        try:
            crop, _ = ss.matcher.fe._crop(ss.drone.true_pos)
            if crop.size > 0:
                kp_img = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        except Exception:
            pass

    if kp_img is not None:
        try:
            kp_rgb = cv2.cvtColor(kp_img, cv2.COLOR_BGR2RGB)
            kp_rgb = np.transpose(kp_rgb, (1, 0, 2))
            pov_surf = pygame.surfarray.make_surface(kp_rgb)
            # Scale to fit panel
            target_w = pw - 12
            target_h = pov_h
            pov_scaled = pygame.transform.smoothscale(pov_surf, (target_w, target_h))
            surface.blit(pov_scaled, (6, pov_y))
        except Exception:
            surface.blit(f_hud.render("No camera feed", True, RED), (6, pov_y + 20))
    else:
        surface.blit(f_hud.render("No camera feed", True, GRAY), (6, pov_y + 20))

    # Bottom info bar
    info_y = ph - 32

    # Matcher status
    ms_txt = ss.pov_matcher_status or "IDLE"
    ms_col = GREEN if "CONFIRMED" in ms_txt else YELLOW if "SIFT" in ms_txt else CYAN
    surface.blit(f_hud.render(f"MATCHER: {ms_txt}", True, ms_col), (6, info_y))

    # Keypoint count
    kp_count = ss.localizer.last_kp_count if ss.localizer else 0
    kp_col = GREEN if kp_count > 30 else YELLOW if kp_count > 10 else RED
    surface.blit(f_hud.render(f"KPs: {kp_count}", True, kp_col), (6, info_y + 14))

    # Confidence bar
    loc_conf = ss.localizer.confidence if ss.localizer else ss.confidence
    bar_x = pw - 130
    bar_w = 120
    draw_progress_bar(surface, bar_x, info_y + 2, bar_w, 10, loc_conf,
                      confidence_color(loc_conf))
    surface.blit(f_hud.render(f"{loc_conf*100:.0f}%", True, confidence_color(loc_conf)),
                 (bar_x + bar_w + 4, info_y))

    panel_border(surface)


# ═══════════════════════════════════════════════════════════════════
# TELEMETRY / DEBUG PANEL
# ═══════════════════════════════════════════════════════════════════

def render_telemetry_panel(surface, ss, fonts):
    """Render localization debug data."""
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    panel_background(surface)

    surface.blit(f_hud.render("LOCALIZATION DEBUG", True, CYAN), (6, 2))
    pygame.draw.line(surface, DARK_CYAN, (5, 16), (pw - 5, 16), 1)

    y = 20
    line_h = 14

    if ss.localizer:
        loc = ss.localizer
        items = [
            (f"Est: ({int(loc.estimated_pos[0])},{int(loc.estimated_pos[1])})", WHITE),
            (f"Mode: {loc.loc_mode}", GREEN if loc.loc_mode == LOC_NORMAL else YELLOW if loc.loc_mode == LOC_SEARCHING else RED),
            (f"Conf: {loc.confidence*100:.1f}%", confidence_color(loc.confidence)),
            (f"Matcher: {loc.matcher_used}", CYAN),
            (f"RANSAC: {loc.ransac_inliers_pct*100:.0f}%", GREEN if loc.ransac_inliers_pct > 0.5 else YELLOW),
            (f"Search: {loc.search_window_size}px", WHITE),
            (f"Speed: {loc.get_speed():.1f}px/f", WHITE),
            (f"Lost Timer: {loc.lost_timer:.1f}s", RED if loc.lost_timer > 2 else WHITE),
        ]
    elif ss.drone:
        items = [
            (f"Position: ({int(ss.drone.est_x)},{int(ss.drone.est_y)})", WHITE),
            (f"Confidence: {ss.confidence*100:.1f}%", confidence_color(ss.confidence)),
        ]
    else:
        items = [("No drone active", GRAY)]

    for txt, col in items:
        surface.blit(f_hud.render(txt, True, col), (6, y))
        y += line_h

    # Match scores breakdown
    if ss.match_scores:
        y += 4
        pygame.draw.line(surface, DARK_CYAN, (5, y), (pw - 5, y), 1)
        y += 4
        surface.blit(f_hud.render("Score Breakdown:", True, DARK_CYAN), (6, y))
        y += line_h
        for key, val in ss.match_scores.items():
            col = GREEN if val > 0.3 else YELLOW if val > 0.15 else RED
            surface.blit(f_hud.render(f"  {key.upper()}: {val*100:.1f}%", True, col), (6, y))
            y += line_h

    panel_border(surface)


# ═══════════════════════════════════════════════════════════════════
# PERFORMANCE PANEL
# ═══════════════════════════════════════════════════════════════════

def render_performance_panel(surface, ss, fonts, clock):
    """Render FPS, frame time, processing mode."""
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    panel_background(surface)

    fps = clock.get_fps()

    # Title
    surface.blit(f_hud.render("PERFORMANCE MONITOR", True, CYAN), (6, 2))
    pygame.draw.line(surface, DARK_CYAN, (5, 16), (pw - 5, 16), 1)

    # FPS
    fps_col = GREEN if fps >= 50 else YELLOW if fps >= 30 else RED
    surface.blit(f_hud.render(f"FPS: {fps:.0f}", True, fps_col), (6, 20))

    # Frame time
    surface.blit(f_hud.render(f"FRAME: {ss.frame_time_ms:.1f}ms", True, WHITE), (6, 34))

    # Match time
    surface.blit(f_hud.render(f"MATCH: {ss.match_time_ms:.1f}ms", True, WHITE), (6, 48))

    # Localize time
    surface.blit(f_hud.render(f"LOCALIZE: {ss.localize_time_ms:.1f}ms", True, WHITE), (6, 62))

    # Processing mode
    pm = ss.pipeline.display_mode
    pm_col = GREEN if pm == PROC_MODE_GPU else CYAN if pm == PROC_MODE_NPU else YELLOW
    surface.blit(f_hud.render(f"MODE: {pm}", True, pm_col), (6, 76))

    # FPS Sparkline
    if len(ss.fps_history) > 1:
        spark_x = 100
        spark_y = 20
        spark_w = min(75, pw - 110)
        spark_h = 14
        pygame.draw.rect(surface, (20, 20, 40), (spark_x, spark_y, spark_w, spark_h))
        max_fps = max(max(ss.fps_history), 1)
        n = len(ss.fps_history)
        step = spark_w / max(n - 1, 1)
        pts = []
        for i, fv in enumerate(ss.fps_history):
            sx = int(spark_x + i * step)
            sy = int(spark_y + spark_h - (fv / max_fps) * spark_h)
            pts.append((sx, clamp(sy, spark_y, spark_y + spark_h)))
        if len(pts) >= 2:
            pygame.draw.lines(surface, fps_col, False, pts, 1)
        pygame.draw.rect(surface, DARK_CYAN, (spark_x, spark_y, spark_w, spark_h), 1)

    panel_border(surface)


# ═══════════════════════════════════════════════════════════════════
# DECISION PANEL
# ═══════════════════════════════════════════════════════════════════

def render_decision_panel(surface, ss, fonts):
    """Decision explanation rolling log."""
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    panel_background(surface, 190)

    surface.blit(f_hud.render("DECISION EXPLANATION", True, AMBER), (6, 3))
    pygame.draw.line(surface, (200, 140, 0), (5, 17), (pw - 5, 17), 1)

    now = time.time()
    for i, (ts, msg, col) in enumerate(reversed(ss.decision_explainer.entries)):
        age = now - ts
        fade = max(0.4, 1.0 - age / 15.0)
        faded = (int(col[0] * fade), int(col[1] * fade), int(col[2] * fade))
        ey = 20 + i * 16
        if ey + 14 > ph:
            break
        prefix = "\u25b6" if i == 0 else " "
        surface.blit(f_hud.render(f"{prefix} {msg}", True, faded), (6, ey))

    panel_border(surface, AMBER, brackets=True)


# ═══════════════════════════════════════════════════════════════════
# CONFIDENCE HISTORY GRAPH
# ═══════════════════════════════════════════════════════════════════

def render_confidence_graph(surface, ss, fonts):
    """Confidence history sparkline."""
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    panel_background(surface)

    surface.blit(f_hud.render("CONF HISTORY", True, DARK_CYAN), (4, 2))

    graph_y = 14
    graph_h = ph - 18

    n = len(ss.confidence_history)
    if n >= 2:
        step_x = (pw - 8) / max(n - 1, 1)
        pts = []
        for i, cv_val in enumerate(ss.confidence_history):
            px = int(4 + i * step_x)
            py_pt = int(graph_y + graph_h - cv_val * graph_h)
            py_pt = clamp(py_pt, graph_y, graph_y + graph_h)
            pts.append((px, py_pt))

        for i in range(1, len(pts)):
            cv_val = ss.confidence_history[i]
            col = GREEN if cv_val > 0.6 else YELLOW if cv_val > 0.3 else RED
            pygame.draw.line(surface, col, pts[i - 1], pts[i], 1)

    if ss.confidence_history:
        cur = ss.confidence_history[-1]
        cc = confidence_color(cur)
        cv_txt = f_hud.render(f"{cur*100:.0f}%", True, cc)
        surface.blit(cv_txt, (pw - cv_txt.get_width() - 4, 2))

    panel_border(surface, DARK_CYAN)


# ═══════════════════════════════════════════════════════════════════
# PROCESS LOG
# ═══════════════════════════════════════════════════════════════════

def render_process_log(surface, ss, fonts):
    """Process flow log showing last N actions."""
    if not ss.process_log:
        return
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    panel_background(surface)

    surface.blit(f_hud.render("PROCESS LOG", True, DARK_CYAN), (6, 2))

    now = time.time()
    for i, (ts, msg, col) in enumerate(reversed(ss.process_log)):
        age = now - ts
        fade = max(0.3, 1.0 - age / 12.0)
        faded = (int(col[0] * fade), int(col[1] * fade), int(col[2] * fade))
        ey = 18 + i * 16
        if ey + 14 > ph:
            break
        prefix = ">" if i == 0 else " "
        surface.blit(f_hud.render(f"{prefix} {msg}", True, faded), (6, ey))

    panel_border(surface, DARK_CYAN)


# ═══════════════════════════════════════════════════════════════════
# COMPASS
# ═══════════════════════════════════════════════════════════════════

def render_compass(surface, ss, fonts):
    """Compass bar with heading indicator."""
    if ss.drone is None:
        return
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    panel_background(surface)

    hdeg = (-math.degrees(ss.smooth_heading) + 90) % 360

    dirs_list = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    angles = [0, 45, 90, 135, 180, 225, 270, 315]

    center_px = pw // 2
    px_per_deg = pw / 180.0

    for lbl, da in zip(dirs_list, angles):
        offset_deg = ((da - hdeg + 180) % 360) - 180
        if -90 <= offset_deg <= 90:
            lx = int(center_px + offset_deg * px_per_deg)
            is_main = lbl in ("N", "S", "E", "W")
            col = CYAN if is_main else DARK_CYAN
            txt = f_hud.render(lbl, True, col)
            surface.blit(txt, (lx - txt.get_width() // 2, 3))
            if is_main:
                pygame.draw.line(surface, col, (lx, 18), (lx, ph - 2), 1)

    # Center tick
    cx = center_px
    pygame.draw.polygon(surface, CYAN, [(cx, ph), (cx - 4, ph + 5), (cx + 4, ph + 5)])

    panel_border(surface, DARK_CYAN, brackets=False)


# ═══════════════════════════════════════════════════════════════════
# MINIMAP
# ═══════════════════════════════════════════════════════════════════

def render_minimap(surface, ss, fonts, minimap_surf):
    """Render minimap with path and drone dot."""
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    panel_background(surface, 190)

    if minimap_surf is None:
        panel_border(surface, CYAN)
        return

    # Scale minimap into surface
    src_w, src_h = minimap_surf.get_size()
    if src_w > 0 and src_h > 0:
        scale = min(pw / src_w, ph / src_h)
        dst_w = int(src_w * scale)
        dst_h = int(src_h * scale)
    else:
        dst_w, dst_h, scale = pw, ph, 1.0

    off_x = (pw - dst_w) // 2
    off_y = (ph - dst_h) // 2

    scaled_mm = pygame.transform.smoothscale(minimap_surf, (dst_w, dst_h))
    surface.blit(scaled_mm, (off_x, off_y))

    sx = dst_w / ss.img_w if ss.img_w > 0 else 1
    sy = dst_h / ss.img_h if ss.img_h > 0 else 1

    # Path
    if ss.path and len(ss.path) > 1:
        pts = [(int(off_x + ss.nodes[p][0] * sx), int(off_y + ss.nodes[p][1] * sy))
               for p in ss.path if p in ss.nodes]
        if len(pts) >= 2:
            pygame.draw.lines(surface, CYAN, False, pts, 1)

    # Drone dot
    if ss.drone:
        mdx = int(off_x + ss.drone.est_x * sx)
        mdy = int(off_y + ss.drone.est_y * sy)
        pygame.draw.circle(surface, GREEN, (mdx, mdy), max(2, int(3 * scale)))

        if ss.show_true_pos:
            tdx = int(off_x + ss.drone.x * sx)
            tdy = int(off_y + ss.drone.y * sy)
            pygame.draw.circle(surface, (255, 60, 60), (tdx, tdy), max(1, int(2 * scale)))

    panel_border(surface, CYAN)

    loc_label = f"  [{ss.localizer.loc_mode}]" if ss.localizer else ""
    surface.blit(f_hud.render(f"MINIMAP{loc_label}", True, CYAN), (2, ph - 14))


# ═══════════════════════════════════════════════════════════════════
# INTELLIGENCE OVERLAY
# ═══════════════════════════════════════════════════════════════════

def render_intelligence_overlay(surface, ss, fonts):
    """Intelligence status — vision mode, learning mode, failure prediction."""
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    panel_background(surface)

    # Vision Mode
    vm = ss.vision_degradation.mode if ss.vision_degradation else "CLEAR"
    vm_col = GREEN if "CLEAR" in vm else YELLOW if "NOISY" in vm else ORANGE if "BLUR" in vm else RED
    surface.blit(f_hud.render(f"Vision: {vm}", True, vm_col), (6, 4))

    # Learning Mode
    lm_count = ss.learning_memory.penalized_count if ss.learning_memory else 0
    lm_txt = f"Learning: ACTIVE ({lm_count} regions)"
    lm_col = GREEN if lm_count == 0 else YELLOW if lm_count < 3 else ORANGE
    surface.blit(f_hud.render(lm_txt, True, lm_col), (6, 20))

    # Failure Prediction
    fp_active = ss.failure_predictor and ss.failure_predictor.warning_active
    fp_txt = "Prediction: \u26a0 WARNING" if fp_active else "Prediction: OK"
    fp_col = RED if fp_active else GREEN
    surface.blit(f_hud.render(fp_txt, True, fp_col), (6, 36))

    panel_border(surface, DARK_CYAN)


# ═══════════════════════════════════════════════════════════════════
# HUD BAR (BOTTOM)
# ═══════════════════════════════════════════════════════════════════

def render_hud(surface, ss, fonts):
    """Bottom HUD bar — full-width status bar with columns of data."""
    sw, sh = surface.get_size()
    f_hud = fonts['hud']

    # Background
    bar = pygame.Surface((sw, sh), pygame.SRCALPHA)
    bar.fill((5, 5, 25, 235))
    surface.blit(bar, (0, 0))
    pygame.draw.line(surface, CYAN, (0, 0), (sw, 0), 2)

    y1 = 8
    y2 = 28
    cw = sw // 7

    # Col 1: Estimated Position
    if ss.drone:
        surface.blit(f_hud.render(f"EST POS ({int(ss.drone.est_x)},{int(ss.drone.est_y)})", True, CYAN), (10, y1))
        if ss.show_true_pos:
            from utils import euclidean_dist
            err = euclidean_dist(ss.drone.true_pos, ss.drone.pos)
            surface.blit(f_hud.render(f"TRUE ({int(ss.drone.x)},{int(ss.drone.y)}) Err:{err:.0f}px", True, (255, 100, 100)), (10, y2))
        else:
            st_txt = ss.sub_state or ss.state
            sc = GREEN if "COMPLETE" in st_txt else CYAN if "MOVING" in st_txt else YELLOW if "RETRY" in st_txt or "MATCH" in st_txt else RED if "REPLAN" in st_txt else WHITE
            surface.blit(f_hud.render(f"STATUS  {st_txt}", True, sc), (10, y2))
    else:
        surface.blit(f_hud.render("EST POS (---)", True, CYAN), (10, y1))

    # Col 2: Node target
    if ss.path and ss.path_idx < len(ss.path):
        surface.blit(f_hud.render(f"TARGET  Node {ss.path[ss.path_idx]}", True, WHITE), (cw, y1))
        surface.blit(f_hud.render(f"STEP    {ss.path_idx}/{len(ss.path)-1}", True, WHITE), (cw, y2))
    else:
        surface.blit(f_hud.render("TARGET  ---", True, WHITE), (cw, y1))

    # Col 3: Localization Confidence
    loc_conf = ss.localizer.confidence if ss.localizer else ss.confidence
    lcc = confidence_color(loc_conf)
    surface.blit(f_hud.render(f"LOC CONF  {loc_conf*100:.1f}%", True, lcc), (cw * 2, y1))
    draw_progress_bar(surface, cw * 2, y2 + 2, 120, 12, loc_conf, lcc)

    # Col 4: Localization Mode
    if ss.localizer:
        lm = ss.localizer.loc_mode
        lm_col = GREEN if lm == LOC_NORMAL else YELLOW if lm == LOC_SEARCHING else RED
        surface.blit(f_hud.render(f"LOC MODE  {lm}", True, lm_col), (cw * 3, y1))
        speed_txt = f"SPEED  {ss.localizer.get_speed():.1f}px/f"
        surface.blit(f_hud.render(speed_txt, True, WHITE), (cw * 3, y2))
    elif ss.matcher:
        mu = ss.matcher.matcher_used
        surface.blit(f_hud.render(f"MATCHER  {mu}", True, WHITE), (cw * 3, y1))
        mc = YELLOW if ss.accurate_mode else GREEN
        surface.blit(f_hud.render(f"MODE  {'ACCURATE' if ss.accurate_mode else 'FAST'}", True, mc), (cw * 3, y2))

    # Col 5: Match confidence
    cc = confidence_color(ss.confidence)
    surface.blit(f_hud.render(f"MATCH  {ss.confidence*100:.1f}%", True, cc), (cw * 4, y1))


# ═══════════════════════════════════════════════════════════════════
# STATUS BANNER (TOP CENTER)
# ═══════════════════════════════════════════════════════════════════

def render_status_banner(surface, ss, fonts):
    """Dynamic status banner overlay at the top center."""
    if ss.status_banner_timer <= 0 or not ss.status_banner_text:
        return

    sw, sh = surface.get_size()
    f_large = fonts['large']
    alpha = int(clamp(ss.status_banner_timer / 0.5, 0, 1) * 220)

    txt = f_large.render(ss.status_banner_text, True, ss.status_banner_color)
    tw = txt.get_width()
    th = txt.get_height()
    bw = tw + 50
    bh = th + 16
    bx = sw // 2 - bw // 2
    by = 8

    bg = pygame.Surface((bw, bh), pygame.SRCALPHA)
    bg.fill((10, 12, 28, min(alpha, 200)))
    surface.blit(bg, (bx, by))

    pygame.draw.rect(surface, ss.status_banner_color, (bx, by, bw, bh), 1, border_radius=4)
    draw_corner_brackets(surface, (bx, by, bw, bh), ss.status_banner_color, 8, 1)
    surface.blit(txt, (bx + 25, by + 8))


# ═══════════════════════════════════════════════════════════════════
# TARGET LOCK ANIMATION
# ═══════════════════════════════════════════════════════════════════

def render_target_lock(surface, ss, transformer, fonts):
    """Shrinking circle animation on node confirmation/failure."""
    if not ss.target_lock_active or ss.target_lock_timer <= 0:
        return

    progress = ss.target_lock_timer / ss.target_lock_duration
    lx, ly = transformer.world_to_panel(*ss.target_lock_pos)
    lx, ly = int(lx), int(ly)

    max_r = 40
    min_r = 8
    r = int(min_r + (max_r - min_r) * progress)
    alpha = int(clamp(progress * 200, 0, 200))

    lock_surf = pygame.Surface((max_r * 2 + 4, max_r * 2 + 4), pygame.SRCALPHA)
    center = max_r + 2
    pygame.draw.circle(lock_surf, (*ss.target_lock_color, alpha), (center, center), r, 3)

    if progress < 0.5:
        ch_len = int(6 + 4 * (1.0 - progress))
        pygame.draw.line(lock_surf, (*ss.target_lock_color, alpha),
                         (center - ch_len, center), (center + ch_len, center), 1)
        pygame.draw.line(lock_surf, (*ss.target_lock_color, alpha),
                         (center, center - ch_len), (center, center + ch_len), 1)

    surface.blit(lock_surf, (lx - center, ly - center))

    if progress < 0.3:
        f_hud = fonts['hud']
        ltxt = f_hud.render("LOCKED", True, ss.target_lock_color)
        surface.blit(ltxt, (lx - ltxt.get_width() // 2, ly + max_r + 4))
