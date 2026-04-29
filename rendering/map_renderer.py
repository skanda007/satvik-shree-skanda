"""
Map renderer — draws satellite map, nodes, paths, drone, overlays onto a surface.

All drawing goes to a provided surface (UIBox internal surface).
Uses CoordinateTransformer for all position conversions.
"""

import math
import numpy as np
import pygame

from utils import clamp, euclidean_dist, confidence_color, pulse
from constants import (
    BLACK, WHITE, GRAY, DARK_GRAY, GREEN, DARK_GREEN, RED, DARK_RED,
    CYAN, DARK_CYAN, YELLOW, ORANGE, BLUE,
    LOC_NORMAL, LOC_SEARCHING, LOC_LOST,
    SEARCH_WINDOW_NORMAL, SEARCH_WINDOW_SEARCH,
    HUD_HEIGHT,
)
from rendering.pipeline import CoordinateTransformer


def render_map(surface, ss, transformer, fonts, sat_surface,
               reveal_surface_cache=None, minimap_surf=None):
    """Render the full map content onto the given surface.

    Parameters:
        surface          : pygame.Surface to draw on (the MapBox internal surface)
        ss               : SimulationState (read-only)
        transformer      : CoordinateTransformer for this panel
        fonts            : dict with 'hud', 'small', 'large' pygame.font.Font
        sat_surface      : pygame.Surface of the satellite image (full res)
        reveal_surface_cache : pre-computed fog-of-war surface or None
        minimap_surf     : pre-scaled minimap surface or None
    """
    pw, ph = surface.get_size()
    f_hud = fonts['hud']
    dst_w, dst_h = transformer.dst_size
    off_x, off_y = transformer.offset_in_panel

    # --- Background ---
    surface.fill(BLACK)

    # --- Satellite / reveal ---
    if reveal_surface_cache is not None:
        scaled = pygame.transform.smoothscale(reveal_surface_cache, (dst_w, dst_h))
    elif sat_surface is not None:
        scaled = pygame.transform.smoothscale(sat_surface, (dst_w, dst_h))
    else:
        scaled = None
    if scaled:
        surface.blit(scaled, (off_x, off_y))

    # --- Heatmap overlay ---
    if ss.heatmap is not None:
        _render_heatmap(surface, ss.heatmap, transformer)

    # --- Path edges ---
    if ss.path and len(ss.path) > 1:
        for i in range(len(ss.path) - 1):
            n1, n2 = ss.path[i], ss.path[i + 1]
            if n1 not in ss.nodes or n2 not in ss.nodes:
                continue
            p1 = transformer.world_to_panel(*ss.nodes[n1])
            p2 = transformer.world_to_panel(*ss.nodes[n2])
            p1 = (int(p1[0]), int(p1[1]))
            p2 = (int(p2[0]), int(p2[1]))

            if i < ss.path_idx - 1:
                pygame.draw.line(surface, DARK_GREEN, p1, p2, 2)
            elif i == ss.path_idx - 1:
                col = CYAN if int(ss.anim_t * 6) % 2 else DARK_CYAN
                pygame.draw.line(surface, col, p1, p2, 3)
            else:
                pygame.draw.line(surface, DARK_GRAY, p1, p2, 1)

    # --- Nodes ---
    for nid, pos in ss.nodes.items():
        sx, sy = transformer.world_to_panel(*pos)
        x, y = int(sx), int(sy)

        if nid in ss.blocked:
            pygame.draw.circle(surface, DARK_RED, (x, y), 8)
            pygame.draw.line(surface, RED, (x - 5, y - 5), (x + 5, y + 5), 2)
            pygame.draw.line(surface, RED, (x + 5, y - 5), (x - 5, y + 5), 2)
            continue

        nt = ss.node_types.get(nid, "normal")
        if nid in ss.confirmed:
            pygame.draw.circle(surface, GREEN, (x, y), 7)
            pygame.draw.circle(surface, WHITE, (x, y), 7, 2)
        elif nid in ss.skipped:
            pygame.draw.circle(surface, ORANGE, (x, y), 7)
        elif nt == "source":
            pygame.draw.circle(surface, GREEN, (x, y), 9)
            pygame.draw.circle(surface, WHITE, (x, y), 9, 2)
        elif nt == "dest":
            ar = int(14 + 5 * math.sin(ss.anim_t * 4))
            as_ = pygame.Surface((ar * 2, ar * 2), pygame.SRCALPHA)
            pygame.draw.circle(as_, (255, 50, 50, 70), (ar, ar), ar)
            surface.blit(as_, (x - ar, y - ar))
            pygame.draw.circle(surface, RED, (x, y), 9)
        else:
            pygame.draw.circle(surface, (150, 150, 150), (x, y), 5)

        lbl = f_hud.render(str(nid), True, WHITE)
        surface.blit(lbl, (x + 10, y - 5))

    # --- Target node indicator ---
    if ss.path and ss.path_idx < len(ss.path):
        tid_draw = ss.path[ss.path_idx]
        if tid_draw in ss.nodes:
            tx, ty = transformer.world_to_panel(*ss.nodes[tid_draw])
            tx, ty = int(tx), int(ty)
            r = int(20 + 8 * math.sin(ss.anim_t * 5))
            ts = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
            pygame.draw.circle(ts, (0, 204, 255, 60), (r, r), r)
            surface.blit(ts, (tx - r, ty - r))
            pygame.draw.circle(surface, CYAN, (tx, ty), 12, 2)

    # --- Drone trail ---
    if ss.drone and len(ss.drone.trail) > 1:
        tl = len(ss.drone.trail)
        step = max(1, tl // 400)
        for i in range(step, tl, step):
            ci = i if i < len(ss.drone.conf_trail) else -1
            c = ss.drone.conf_trail[ci] if 0 <= ci < len(ss.drone.conf_trail) else 0.5
            col = confidence_color(c)
            age_frac = i / max(tl, 1)
            fade = max(80, int(255 * age_frac))
            faded = (min(col[0], fade), min(col[1], fade), min(col[2], fade))
            p1 = transformer.world_to_panel(*ss.drone.trail[i - step])
            p2 = transformer.world_to_panel(*ss.drone.trail[i])
            pygame.draw.line(surface, faded, (int(p1[0]), int(p1[1])),
                             (int(p2[0]), int(p2[1])), 2)

    # --- Drone marker (estimated position) ---
    if ss.drone:
        dx, dy = transformer.world_to_panel(*ss.drone.ipos)
        dx, dy = int(dx), int(dy)
        loc_conf = ss.localizer.confidence if ss.localizer else ss.confidence
        cc = confidence_color(loc_conf)

        # Confidence aura
        ar = int(22 + 8 * math.sin(ss.anim_t * 5))
        aurasf = pygame.Surface((ar * 2, ar * 2), pygame.SRCALPHA)
        pygame.draw.circle(aurasf, (*cc, 45), (ar, ar), ar)
        surface.blit(aurasf, (dx - ar, dy - ar))

        # Shadow
        shadow_surf = pygame.Surface((28, 28), pygame.SRCALPHA)
        pygame.draw.circle(shadow_surf, (0, 0, 0, 40), (14, 14), 12)
        surface.blit(shadow_surf, (dx - 14 + 3, dy - 14 + 4))

        # Crosshair
        pygame.draw.line(surface, CYAN, (dx - 16, dy), (dx - 6, dy), 1)
        pygame.draw.line(surface, CYAN, (dx + 6, dy), (dx + 16, dy), 1)
        pygame.draw.line(surface, CYAN, (dx, dy - 16), (dx, dy - 6), 1)
        pygame.draw.line(surface, CYAN, (dx, dy + 6), (dx, dy + 16), 1)

        # Quadcopter shape with heading
        a = ss.smooth_heading
        sz = 12
        arm_len = sz * 0.8
        for arm_angle_offset in [0.785, 2.356, 3.927, 5.498]:
            aa = a + arm_angle_offset
            ax_end = dx + int(arm_len * math.cos(aa))
            ay_end = dy + int(arm_len * math.sin(aa))
            pygame.draw.line(surface, CYAN, (dx, dy), (ax_end, ay_end), 2)
            pygame.draw.circle(surface, WHITE, (ax_end, ay_end), 3, 1)

        pygame.draw.circle(surface, CYAN, (dx, dy), 4)
        pygame.draw.circle(surface, WHITE, (dx, dy), 4, 1)

        # Heading arrow
        arrow_len = sz + 4
        ax_tip = dx + int(arrow_len * math.cos(a))
        ay_tip = dy + int(arrow_len * math.sin(a))
        pygame.draw.line(surface, GREEN, (dx, dy), (ax_tip, ay_tip), 2)

        # True position ghost
        tx, ty = transformer.world_to_panel(*ss.drone.true_ipos)
        tx, ty = int(tx), int(ty)
        ghost_surf = pygame.Surface((20, 20), pygame.SRCALPHA)
        pygame.draw.circle(ghost_surf, (255, 60, 60, 60), (10, 10), 7)
        surface.blit(ghost_surf, (tx - 10, ty - 10))
        pygame.draw.circle(surface, (255, 60, 60), (tx, ty), 3)

        # Error line
        error_dist = euclidean_dist(ss.drone.true_pos, ss.drone.pos)
        if error_dist > 3:
            err_txt = f_hud.render(f"{error_dist:.0f}px", True, YELLOW)
            mid_x = (dx + tx) // 2
            mid_y = (dy + ty) // 2
            surface.blit(err_txt, (mid_x + 5, mid_y - 8))

    # --- Search visualization ---
    if ss.drone and ss.localizer and ss.localizer.loc_mode != LOC_NORMAL:
        _render_search_viz(surface, ss, transformer, f_hud)

    # --- Target direction arrow ---
    _render_target_arrow(surface, ss, transformer)

    # --- Flash overlay ---
    if ss.flash_t > 0 and ss.flash_col:
        fs = pygame.Surface((pw, ph), pygame.SRCALPHA)
        fa = int(clamp(ss.flash_t * 80, 0, 100))
        fs.fill((*ss.flash_col, fa))
        surface.blit(fs, (0, 0))

    # --- Replan flash ---
    if ss.replan_flash > 0:
        rt = fonts['large'].render("ADAPTIVE REPLANNING ACTIVE", True, YELLOW)
        rx = pw // 2 - rt.get_width() // 2
        ry = ph // 2 - 20
        bx = pygame.Surface((rt.get_width() + 40, rt.get_height() + 20), pygame.SRCALPHA)
        bx.fill((0, 0, 0, 160))
        surface.blit(bx, (rx - 20, ry - 10))
        surface.blit(rt, (rx, ry))

    # --- Failure prediction warning ---
    if ss.failure_predictor and ss.failure_predictor.warning_active:
        _render_failure_warning(surface, ss, transformer, fonts)


# ── Internal helpers ──────────────────────────────────────────────

def _render_heatmap(surface, heatmap, transformer):
    """Render the uncertainty heatmap as a semi-transparent overlay."""
    for gy in range(heatmap.rows):
        for gx in range(heatmap.cols):
            val = heatmap.grid[gy, gx]
            if val > 0.45:
                continue
            # Low confidence → show red overlay
            alpha = int((0.5 - val) * 200)
            alpha = clamp(alpha, 0, 80)
            wx = gx * heatmap.CELL_SIZE + heatmap.CELL_SIZE // 2
            wy = gy * heatmap.CELL_SIZE + heatmap.CELL_SIZE // 2
            px, py = transformer.world_to_panel(wx, wy)
            cell_sz = transformer.scale_value(heatmap.CELL_SIZE)
            cs = pygame.Surface((cell_sz, cell_sz), pygame.SRCALPHA)
            cs.fill((255, 60, 60, alpha))
            surface.blit(cs, (int(px - cell_sz // 2), int(py - cell_sz // 2)))


def _render_search_viz(surface, ss, transformer, f_hud):
    """Pulsing search window when localization confidence is low."""
    dx, dy = transformer.world_to_panel(*ss.drone.ipos)
    dx, dy = int(dx), int(dy)
    sr = transformer.scale_value(ss.localizer.search_window_size)
    p_val = pulse(ss.anim_t, speed=2.0, lo=0.15, hi=0.45)
    alpha = int(p_val * 255)
    search_col = YELLOW if ss.localizer.loc_mode == LOC_SEARCHING else RED

    search_surf = pygame.Surface((sr * 2, sr * 2), pygame.SRCALPHA)
    pygame.draw.rect(search_surf, (*search_col, int(alpha * 0.3)),
                     (0, 0, sr * 2, sr * 2))
    pygame.draw.rect(search_surf, (*search_col, alpha),
                     (0, 0, sr * 2, sr * 2), 2)
    surface.blit(search_surf, (dx - sr, dy - sr))

    mode_lbl = "SEARCH MODE ACTIVE" if ss.localizer.loc_mode == LOC_SEARCHING else "POSITION LOST"
    lbl_surf = f_hud.render(mode_lbl, True, search_col)
    lbl_bg = pygame.Surface((lbl_surf.get_width() + 10, lbl_surf.get_height() + 4), pygame.SRCALPHA)
    lbl_bg.fill((0, 0, 0, 160))
    lbl_x = dx - lbl_surf.get_width() // 2
    lbl_y = dy - sr - 20
    surface.blit(lbl_bg, (lbl_x - 5, lbl_y - 2))
    surface.blit(lbl_surf, (lbl_x, lbl_y))


def _render_target_arrow(surface, ss, transformer):
    """Arrow from drone pointing toward next target node."""
    if ss.drone is None or not ss.path or ss.path_idx >= len(ss.path):
        return
    tid = ss.path[ss.path_idx]
    if tid not in ss.nodes:
        return
    dx, dy = transformer.world_to_panel(*ss.drone.ipos)
    tx, ty = transformer.world_to_panel(*ss.nodes[tid])
    ddx = tx - dx
    ddy = ty - dy
    dist = math.sqrt(ddx * ddx + ddy * ddy)
    if dist < 30:
        return
    arrow_len = min(55, dist * 0.25)
    ux, uy = ddx / dist, ddy / dist
    sx = int(dx + ux * 18)
    sy = int(dy + uy * 18)
    ex = int(dx + ux * (18 + arrow_len))
    ey = int(dy + uy * (18 + arrow_len))

    loc_conf = ss.localizer.confidence if ss.localizer else ss.confidence
    arr_col = confidence_color(loc_conf)
    pygame.draw.line(surface, arr_col, (sx, sy), (ex, ey), 2)

    perp_x, perp_y = -uy, ux
    head_sz = 7
    h1 = (int(ex - ux * head_sz + perp_x * head_sz),
          int(ey - uy * head_sz + perp_y * head_sz))
    h2 = (int(ex - ux * head_sz - perp_x * head_sz),
          int(ey - uy * head_sz - perp_y * head_sz))
    pygame.draw.polygon(surface, arr_col, [(int(ex), int(ey)), h1, h2])


def _render_failure_warning(surface, ss, transformer, fonts):
    """Draw failure prediction warning overlay."""
    if ss.failure_predictor.warning_rect is None:
        return
    rx, ry, rw, rh = ss.failure_predictor.warning_rect
    px, py = transformer.world_to_panel(rx, ry)
    sw = transformer.scale_value(rw)
    sh = transformer.scale_value(rh)
    px, py = int(px), int(py)

    p_val = pulse(ss.anim_t, speed=4.0, lo=0.3, hi=1.0)
    alpha = int(p_val * 180)

    warn_surf = pygame.Surface((sw + 8, sh + 8), pygame.SRCALPHA)
    pygame.draw.rect(warn_surf, (255, 60, 60, int(alpha * 0.3)), (0, 0, sw + 8, sh + 8))
    pygame.draw.rect(warn_surf, (255, 60, 60, alpha), (0, 0, sw + 8, sh + 8), 3)
    surface.blit(warn_surf, (px - 4, py - 4))
