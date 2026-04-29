"""
Full-screen modal renderers — loading, mode select, node marking,
settings, mission complete, replay, post-replay.

These are NOT UIBox-based: they replace the entire screen when active.
They draw directly to the main screen surface.
"""

import os
import sys
import math
import time
import json

import pygame
import cv2
import numpy as np

from utils import clamp, euclidean_dist, confidence_color, pulse, lerp
from constants import (
    BLACK, WHITE, GRAY, DARK_GRAY, GREEN, DARK_GREEN, RED, DARK_RED,
    CYAN, DARK_CYAN, YELLOW, ORANGE, BLUE, AMBER,
    PANEL_BG, HUD_HEIGHT, GRID_SPACING,
    NAV_MODE_MANUAL, NAV_MODE_ASTAR,
    STATE_LOADING, STATE_MODE_SELECT, STATE_NODE_MARKING, STATE_SETTINGS,
    STATE_MISSION_COMPLETE, STATE_REPLAY, STATE_POST_REPLAY,
    REPLAY_EVENT_FAIL, REPLAY_EVENT_RETRY, REPLAY_EVENT_REPLAN,
)
from rendering.panel_renderers import (
    draw_corner_brackets, draw_progress_bar, render_status_banner,
)
from simulation.intelligence import ReplaySystem


# ═══════════════════════════════════════════════════════════════════
# LOADING SCREEN
# ═══════════════════════════════════════════════════════════════════

def draw_loading(screen, ss, fonts):
    """Draw the initial loading / image input screen."""
    scr_w, scr_h = screen.get_size()
    f_title = fonts['title']
    f_small = fonts['small']
    f_hud = fonts['hud']

    screen.fill((5, 5, 18))
    elapsed = time.time() - ss.load_t0

    # Animated background grid
    for x in range(0, scr_w, 40):
        alpha = int(15 + 10 * math.sin(elapsed * 2 + x * 0.02))
        pygame.draw.line(screen, (0, alpha, alpha + 10), (x, 0), (x, scr_h))
    for y in range(0, scr_h, 40):
        alpha = int(15 + 10 * math.sin(elapsed * 2 + y * 0.02))
        pygame.draw.line(screen, (0, alpha, alpha + 10), (0, y), (scr_w, y))

    # Title
    title = f_title.render("GPS-FREE DRONE NAVIGATION SYSTEM", True, CYAN)
    screen.blit(title, (scr_w // 2 - title.get_width() // 2, scr_h // 4 - 30))

    sub = f_small.render("Visual Localization & Adaptive Path Planning", True, DARK_CYAN)
    screen.blit(sub, (scr_w // 2 - sub.get_width() // 2, scr_h // 4 + 15))

    # Animated scanning line
    scan_y = int(scr_h // 4 + 40 + 20 * math.sin(elapsed * 3))
    pygame.draw.line(screen, (0, 40, 60), (scr_w // 4, scan_y), (3 * scr_w // 4, scan_y), 1)

    # Input prompt
    cy = scr_h // 2
    prompt = f_small.render("Enter satellite image path (or drag & drop):", True, WHITE)
    screen.blit(prompt, (scr_w // 2 - prompt.get_width() // 2, cy))

    # Input box
    ibw = min(600, scr_w - 100)
    ibx = scr_w // 2 - ibw // 2
    iby = cy + 30
    ibh = 32
    pygame.draw.rect(screen, DARK_GRAY, (ibx, iby, ibw, ibh))
    cursor = "|" if ss.input_active and int(elapsed * 3) % 2 else ""
    it = f_small.render(ss.input_text + cursor, True, GREEN)
    screen.blit(it, (ibx + 8, iby + 7))
    pygame.draw.rect(screen, CYAN, (ibx, iby, ibw, ibh), 1)

    # Help text
    help_lines = [
        "[ENTER]  Load image    [ESC]  Quit    [S]  Settings",
        "Drag & drop: .png .jpg .jpeg .json files",
    ]
    for i, line in enumerate(help_lines):
        ht = f_hud.render(line, True, GRAY)
        screen.blit(ht, (scr_w // 2 - ht.get_width() // 2, iby + 50 + i * 20))

    # Settings button
    sb_txt = f_small.render("[S] Settings", True, DARK_CYAN)
    sb_rect = pygame.Rect(scr_w - sb_txt.get_width() - 30, scr_h - 40,
                           sb_txt.get_width() + 20, 28)
    pygame.draw.rect(screen, DARK_CYAN, sb_rect, 1, border_radius=5)
    screen.blit(sb_txt, (sb_rect.x + 10, sb_rect.y + 5))

    # Status
    if ss.status_msg:
        st = f_hud.render(ss.status_msg, True, ss.status_col)
        screen.blit(st, (scr_w // 2 - st.get_width() // 2, scr_h - 60))

    return sb_rect   # for click detection


# ═══════════════════════════════════════════════════════════════════
# MODE SELECT
# ═══════════════════════════════════════════════════════════════════

def draw_mode_select(screen, ss, fonts):
    """Draw the navigation mode selection screen."""
    scr_w, scr_h = screen.get_size()
    f_title = fonts['title']
    f_small = fonts['small']
    f_hud = fonts['hud']

    screen.fill((5, 5, 18))
    elapsed = time.time() - ss.load_t0

    # Animated background
    for x in range(0, scr_w, 40):
        alpha = int(12 + 8 * math.sin(elapsed * 1.5 + x * 0.015))
        pygame.draw.line(screen, (0, alpha, alpha + 5), (x, 0), (x, scr_h))

    # Title
    title = f_title.render("SELECT NAVIGATION MODE", True, CYAN)
    screen.blit(title, (scr_w // 2 - title.get_width() // 2, scr_h // 4 - 20))

    # Mode options
    cy = scr_h // 2 - 40
    modes = [
        ("1", "Manual Waypoints", "Navigate through nodes in placement order", NAV_MODE_MANUAL),
        ("2", "D* Lite Adaptive", "AI pathfinding with dynamic replanning", NAV_MODE_ASTAR),
    ]
    for key, name, desc, mode_val in modes:
        is_sel = ss.nav_mode == mode_val
        col = GREEN if is_sel else GRAY
        marker = "\u25c9" if is_sel else "\u25cb"

        m_txt = f_small.render(f"  [{key}]  {marker} {name}", True, col)
        screen.blit(m_txt, (scr_w // 2 - 200, cy))
        d_txt = f_hud.render(f"      {desc}", True, DARK_CYAN if is_sel else DARK_GRAY)
        screen.blit(d_txt, (scr_w // 2 - 200, cy + 22))
        cy += 60

    # Help
    help_txt = f_hud.render("[ENTER] Confirm    [ESC] Back    [S] Settings", True, GRAY)
    screen.blit(help_txt, (scr_w // 2 - help_txt.get_width() // 2, scr_h - 60))

    # Settings button
    sb_txt = f_small.render("[S] Settings", True, DARK_CYAN)
    sb_rect = pygame.Rect(scr_w - sb_txt.get_width() - 30, scr_h - 40,
                           sb_txt.get_width() + 20, 28)
    pygame.draw.rect(screen, DARK_CYAN, sb_rect, 1, border_radius=5)
    screen.blit(sb_txt, (sb_rect.x + 10, sb_rect.y + 5))

    # Status
    if ss.status_msg:
        st = f_hud.render(ss.status_msg, True, ss.status_col)
        screen.blit(st, (scr_w // 2 - st.get_width() // 2, scr_h - 90))

    return sb_rect


# ═══════════════════════════════════════════════════════════════════
# NODE MARKING
# ═══════════════════════════════════════════════════════════════════

def draw_node_marking(screen, ss, fonts, sat_surface):
    """Draw the node placement screen with letterboxed map."""
    scr_w, scr_h = screen.get_size()
    f_small = fonts['small']
    f_hud = fonts['hud']

    screen.fill(BLACK)

    # Letterbox the satellite image
    map_rect = None
    if sat_surface is not None:
        src_w, src_h = sat_surface.get_size()
        avail_h = scr_h - 40  # leave room for help text
        scale = min(scr_w / src_w, avail_h / src_h, 1.0)
        dst_w = int(src_w * scale)
        dst_h = int(src_h * scale)
        mx = (scr_w - dst_w) // 2
        my = 0
        map_rect = pygame.Rect(mx, my, dst_w, dst_h)
        scaled = pygame.transform.smoothscale(sat_surface, (dst_w, dst_h))
        screen.blit(scaled, (mx, my))

        sx = dst_w / ss.img_w if ss.img_w > 0 else 1
        sy = dst_h / ss.img_h if ss.img_h > 0 else 1

        # Grid
        if ss.show_grid:
            for gx in range(0, ss.img_w, GRID_SPACING):
                lx = int(mx + gx * sx)
                pygame.draw.line(screen, (30, 40, 60), (lx, my), (lx, my + dst_h), 1)
            for gy in range(0, ss.img_h, GRID_SPACING):
                ly = int(my + gy * sy)
                pygame.draw.line(screen, (30, 40, 60), (mx, ly), (mx + dst_w, ly), 1)

        # Nodes
        for nid, pos in ss.nodes.items():
            nx_s = int(mx + pos[0] * sx)
            ny_s = int(my + pos[1] * sy)
            nt = ss.node_types.get(nid, "normal")
            if nt == "source":
                pygame.draw.circle(screen, GREEN, (nx_s, ny_s), 9)
                pygame.draw.circle(screen, WHITE, (nx_s, ny_s), 9, 2)
            elif nt == "dest":
                pygame.draw.circle(screen, RED, (nx_s, ny_s), 9)
                pygame.draw.circle(screen, WHITE, (nx_s, ny_s), 9, 2)
            else:
                pygame.draw.circle(screen, WHITE, (nx_s, ny_s), 5)
            lbl = f_hud.render(str(nid), True, WHITE)
            screen.blit(lbl, (nx_s + 10, ny_s - 5))

        # Edges between sequential nodes
        ids = sorted(ss.nodes.keys())
        if len(ids) > 1:
            for i in range(len(ids) - 1):
                p1 = ss.nodes[ids[i]]
                p2 = ss.nodes[ids[i + 1]]
                pygame.draw.line(screen, DARK_CYAN,
                                 (int(mx + p1[0] * sx), int(my + p1[1] * sy)),
                                 (int(mx + p2[0] * sx), int(my + p2[1] * sy)), 1)

    # Help text
    hy = scr_h - 35
    help_items = [
        ("LMB", "Place node"), ("RMB", "Remove last"), ("D", "Set destination"),
        ("G", "Grid"), ("E", "Edge snap"), ("S", "START"), ("ESC", "Back"),
    ]
    hx = 10
    for key, desc in help_items:
        kt = f_hud.render(f"[{key}]", True, CYAN)
        dt = f_hud.render(f" {desc}  ", True, GRAY)
        screen.blit(kt, (hx, hy))
        screen.blit(dt, (hx + kt.get_width(), hy))
        hx += kt.get_width() + dt.get_width() + 8

    # Node count
    nc = f_hud.render(f"Nodes: {len(ss.nodes)}  |  Mode: {ss.nav_mode}", True, DARK_CYAN)
    screen.blit(nc, (scr_w - nc.get_width() - 10, hy))

    # Status
    if ss.status_msg:
        st = f_hud.render(ss.status_msg, True, ss.status_col)
        screen.blit(st, (scr_w // 2 - st.get_width() // 2, hy - 20))

    return map_rect


# ═══════════════════════════════════════════════════════════════════
# SETTINGS
# ═══════════════════════════════════════════════════════════════════

def draw_settings(screen, ss, fonts, ui_manager):
    """Draw the settings panel."""
    scr_w, scr_h = screen.get_size()
    f_title = fonts['title']
    f_small = fonts['small']
    f_hud = fonts['hud']

    screen.fill((5, 5, 18))

    # Panel
    pw, ph = min(700, scr_w - 60), min(550, scr_h - 60)
    px = scr_w // 2 - pw // 2
    py = scr_h // 2 - ph // 2

    bg = pygame.Surface((pw, ph), pygame.SRCALPHA)
    bg.fill((10, 12, 28, 235))
    screen.blit(bg, (px, py))
    pygame.draw.rect(screen, CYAN, (px, py, pw, ph), 2, border_radius=8)
    draw_corner_brackets(screen, (px, py, pw, ph), CYAN, 18, 2)

    # Title
    title = f_title.render("SETTINGS", True, CYAN)
    screen.blit(title, (px + pw // 2 - title.get_width() // 2, py + 15))

    y = py + 60
    btn_rects = {}

    # Layout mode toggle
    lm_txt = "Layout Edit: ON" if ui_manager.layout_mode else "Layout Edit: OFF"
    lm_col = GREEN if ui_manager.layout_mode else GRAY
    lm_r = f_small.render(lm_txt, True, lm_col)
    btn = pygame.Rect(px + 30, y, lm_r.get_width() + 20, 28)
    pygame.draw.rect(screen, lm_col, btn, 1, border_radius=4)
    screen.blit(lm_r, (btn.x + 10, btn.y + 5))
    btn_rects["toggle_layout"] = btn
    y += 40

    # Save layout
    sv_r = f_small.render("Save Layout  [S]", True, CYAN)
    btn = pygame.Rect(px + 30, y, sv_r.get_width() + 20, 28)
    pygame.draw.rect(screen, CYAN, btn, 1, border_radius=4)
    screen.blit(sv_r, (btn.x + 10, btn.y + 5))
    btn_rects["save"] = btn
    y += 40

    # Save message
    if ss.settings_save_msg:
        sm = f_hud.render(ss.settings_save_msg, True, GREEN)
        screen.blit(sm, (px + 30, y))
        y += 20

    # Widget visibility toggles
    y += 10
    screen.blit(f_small.render("Panel Visibility:", True, DARK_CYAN), (px + 30, y))
    y += 22

    for box in sorted(ui_manager.boxes, key=lambda b: b.box_id):
        vis_txt = f"\u25c9 {box.box_id}" if box.is_visible else f"\u25cb {box.box_id}"
        vis_col = GREEN if box.is_visible else GRAY
        vr = f_hud.render(vis_txt, True, vis_col)
        vbtn = pygame.Rect(px + 40, y, vr.get_width() + 14, 16)
        screen.blit(vr, (vbtn.x + 4, vbtn.y))
        btn_rects[f"vis_{box.box_id}"] = vbtn

        # Pin toggle
        pin_txt = "\U0001F4CC" if box.is_pinned else "\u25cb"
        pin_col = GREEN if box.is_pinned else DARK_GRAY
        pr = f_hud.render(pin_txt, True, pin_col)
        pbtn = pygame.Rect(px + pw - 80, y, pr.get_width() + 10, 16)
        screen.blit(pr, (pbtn.x + 4, pbtn.y))
        btn_rects[f"pin_{box.box_id}"] = pbtn

        y += 18

    # Help
    esc = f_hud.render("[ESC] Close    [L] Toggle Layout    [S] Save", True, GRAY)
    screen.blit(esc, (px + pw // 2 - esc.get_width() // 2, py + ph - 30))

    return btn_rects


# ═══════════════════════════════════════════════════════════════════
# MISSION COMPLETE
# ═══════════════════════════════════════════════════════════════════

def draw_mission_complete(screen, ss, fonts):
    """Draw the mission complete summary screen."""
    scr_w, scr_h = screen.get_size()
    f_title = fonts['title']
    f_small = fonts['small']

    screen.fill((5, 5, 18))

    t = time.time()
    glow = int(200 + 55 * math.sin(t * 3))

    pw, ph = 520, 520
    px = scr_w // 2 - pw // 2
    py = scr_h // 2 - ph // 2

    panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
    panel.fill((8, 8, 35, 235))
    screen.blit(panel, (px, py))
    pygame.draw.rect(screen, (0, glow, 255), (px, py, pw, ph), 2, border_radius=8)
    draw_corner_brackets(screen, (px, py, pw, ph), CYAN, 18, 2)

    # Title
    title = f_title.render("MISSION COMPLETE", True, GREEN)
    screen.blit(title, (scr_w // 2 - title.get_width() // 2, py + 20))
    pygame.draw.line(screen, DARK_CYAN, (px + 30, py + 55), (px + pw - 30, py + 55), 1)

    # Efficiency
    elapsed = ss.mission_t1 - ss.mission_t0 if ss.mission_t1 else 0
    replans = ss.planner.replan_count if ss.planner else 0
    failed_count = len(ss.skipped)

    planned_distance = 0.0
    if ss.path and len(ss.path) > 1:
        for i in range(len(ss.path) - 1):
            if ss.path[i] in ss.nodes and ss.path[i + 1] in ss.nodes:
                planned_distance += euclidean_dist(ss.nodes[ss.path[i]], ss.nodes[ss.path[i + 1]])

    actual_distance = 0.0
    if ss.drone and len(ss.drone.trail) > 1:
        step = max(1, len(ss.drone.trail) // 500)
        for i in range(step, len(ss.drone.trail), step):
            actual_distance += euclidean_dist(ss.drone.trail[i - step], ss.drone.trail[i])

    efficiency = (planned_distance / actual_distance * 100.0) if actual_distance > 0 else 100.0
    efficiency -= failed_count * 2.0
    efficiency = clamp(efficiency, 0.0, 100.0)
    eff_col = GREEN if efficiency >= 80 else YELLOW if efficiency >= 50 else RED

    eff_txt = f_title.render(f"Mission Efficiency: {efficiency:.1f}%", True, eff_col)
    screen.blit(eff_txt, (scr_w // 2 - eff_txt.get_width() // 2, py + 65))

    draw_progress_bar(screen, px + 40, py + 100, pw - 80, 16, efficiency / 100.0, eff_col)
    pygame.draw.line(screen, DARK_CYAN, (px + 30, py + 125), (px + pw - 30, py + 125), 1)

    # Stats
    stats = [
        (f"Time Taken:        {elapsed:.1f}s", WHITE),
        (f"Path Nodes:        {len(ss.path) if ss.path else 0}", WHITE),
        (f"Confirmed:         {len(ss.confirmed)}", GREEN),
        (f"Failures:          {failed_count}", RED if failed_count > 0 else GREEN),
        (f"Blocked:           {len(ss.blocked)}", RED if len(ss.blocked) > 0 else WHITE),
        (f"Replans:           {replans}", YELLOW if replans > 0 else WHITE),
        (f"Planned Distance:  {planned_distance:.0f}px", CYAN),
        (f"Actual Distance:   {actual_distance:.0f}px", CYAN),
        (f"Processing:        {ss.pipeline.display_mode}", CYAN),
        (f"Vision Mode:       {ss.vision_degradation.mode}", WHITE),
        (f"Regions Learned:   {ss.learning_memory.penalized_count}", YELLOW),
    ]
    for i, (txt, col) in enumerate(stats):
        screen.blit(f_small.render(txt, True, col), (px + 40, py + 140 + i * 26))

    opt_r = f_small.render("[R]  Replay Mission          [ESC]  Menu", True, GRAY)
    screen.blit(opt_r, (scr_w // 2 - opt_r.get_width() // 2, py + ph - 30))


# ═══════════════════════════════════════════════════════════════════
# REPLAY
# ═══════════════════════════════════════════════════════════════════

def draw_replay(screen, ss, fonts, sat_surface):
    """Draw the mission replay with media controls."""
    scr_w, scr_h = screen.get_size()
    f_hud = fonts['hud']
    f_small = fonts['small']
    f_large = fonts['large']
    rs = ss.replay_system
    z = ss.replay_zoom
    anim_t = ss.anim_t
    replay_ui_rects = {}

    def m2s(mx, my):
        return (int((mx - ss.replay_pan_x) * z), int((my - ss.replay_pan_y) * z))

    def m2s_sz(val):
        return max(1, int(val * z))

    # Satellite image
    if z > 1.01 and sat_surface:
        vw = scr_w / z
        vh = scr_h / z
        src = pygame.Rect(int(ss.replay_pan_x), int(ss.replay_pan_y), int(vw), int(vh))
        src.clamp_ip(pygame.Rect(0, 0, ss.img_w, ss.img_h))
        try:
            sub = sat_surface.subsurface(src)
            zoomed = pygame.transform.scale(sub, (scr_w, scr_h))
            screen.blit(zoomed, (0, 0))
        except Exception:
            if sat_surface:
                screen.blit(sat_surface, (0, 0))
    elif sat_surface:
        screen.blit(sat_surface, (0, 0))

    # Trail
    if rs.trail and rs.current_idx > 0:
        end = min(rs.current_idx + 1, len(rs.trail))
        for i in range(1, end):
            c = rs.get_conf_at(i)
            col = GREEN if c >= 0.6 else YELLOW if c >= 0.3 else RED
            p1 = m2s(*rs.trail[i - 1])
            p2 = m2s(*rs.trail[i])
            pygame.draw.line(screen, col, p1, p2, m2s_sz(3))

    # Events
    for idx, evt in rs.events.items():
        if idx < len(rs.trail) and idx <= rs.current_idx:
            sx, sy = m2s(*rs.trail[idx])
            if evt == REPLAY_EVENT_FAIL:
                pygame.draw.circle(screen, RED, (sx, sy), m2s_sz(5))
                screen.blit(f_hud.render("FAIL", True, RED), (sx + 8, sy - 6))
            elif evt == REPLAY_EVENT_RETRY:
                pygame.draw.circle(screen, YELLOW, (sx, sy), m2s_sz(4))
                screen.blit(f_hud.render("RETRY", True, YELLOW), (sx + 8, sy - 6))
            elif evt == REPLAY_EVENT_REPLAN:
                pygame.draw.circle(screen, BLUE, (sx, sy), m2s_sz(5))
                screen.blit(f_hud.render("REPLAN", True, BLUE), (sx + 8, sy - 6))

    # Animated drone dot
    if rs.trail:
        rx, ry = rs.get_interpolated_pos()
        sx, sy = m2s(rx, ry)
        gr = m2s_sz(15)
        glow_s = pygame.Surface((gr * 2, gr * 2), pygame.SRCALPHA)
        pygame.draw.circle(glow_s, (0, 204, 255, 50), (gr, gr), int(gr + 4 * math.sin(anim_t * 5)))
        screen.blit(glow_s, (sx - gr, sy - gr))
        pygame.draw.circle(screen, CYAN, (sx, sy), m2s_sz(8))
        pygame.draw.circle(screen, WHITE, (sx, sy), m2s_sz(8), 2)

    # Node markers
    for nid, pos in ss.nodes.items():
        sx, sy = m2s(int(pos[0]), int(pos[1]))
        nt = ss.node_types.get(nid, "normal")
        col = GREEN if nt == "source" else RED if nt == "dest" else WHITE
        sz = m2s_sz(7) if nt in ("source", "dest") else m2s_sz(4)
        pygame.draw.circle(screen, col, (sx, sy), sz)

    # Free Play toggle
    fp_label = "\u25c9  FREE PLAY" if ss.replay_free_play else "\u25cb  FREE PLAY"
    fp_col = CYAN if ss.replay_free_play else (90, 100, 130)
    fp_r = f_small.render(fp_label, True, fp_col)
    fp_rect = pygame.Rect(scr_w - fp_r.get_width() - 20, 6, fp_r.get_width() + 16, fp_r.get_height() + 8)
    fp_bg = pygame.Surface((fp_rect.w, fp_rect.h), pygame.SRCALPHA)
    fp_bg.fill((0, 204, 255, 35) if ss.replay_free_play else (20, 22, 40, 190))
    screen.blit(fp_bg, fp_rect.topleft)
    pygame.draw.rect(screen, fp_col, fp_rect, 1, border_radius=5)
    screen.blit(fp_r, (fp_rect.x + 8, fp_rect.y + 4))
    replay_ui_rects["free_play"] = fp_rect

    # Media bar
    BAR_H = 74
    BAR_Y = scr_h - BAR_H
    bar_surf = pygame.Surface((scr_w, BAR_H), pygame.SRCALPHA)
    bar_surf.fill((6, 8, 20, 235))
    screen.blit(bar_surf, (0, BAR_Y))
    pygame.draw.line(screen, (0, 180, 230), (0, BAR_Y), (scr_w, BAR_Y), 1)

    prog = rs.get_progress()
    SB_LEFT = 148
    SB_RIGHT = scr_w - 170
    SB_Y = BAR_Y + 14
    SB_H = 12
    SB_W = max(SB_RIGHT - SB_LEFT, 1)
    seek_rect = pygame.Rect(SB_LEFT, SB_Y, SB_W, SB_H)
    replay_ui_rects["seekbar"] = seek_rect

    pygame.draw.rect(screen, (30, 35, 58), seek_rect, border_radius=6)

    # Colored fill
    if rs.trail and len(rs.trail) > 1:
        filled_w = int(SB_W * prog)
        for px_i in range(filled_w):
            ti = int(px_i / SB_W * (len(rs.trail) - 1))
            c = rs.get_conf_at(ti)
            col = (0, 210, 80) if c >= 0.6 else (255, 195, 0) if c >= 0.3 else (255, 55, 55)
            pygame.draw.line(screen, col, (SB_LEFT + px_i, SB_Y + 2),
                             (SB_LEFT + px_i, SB_Y + SB_H - 2))

    # Playhead
    ph_x = clamp(SB_LEFT + int(SB_W * prog), SB_LEFT, SB_LEFT + SB_W)
    pygame.draw.circle(screen, WHITE, (ph_x, SB_Y + SB_H // 2), 8)
    pygame.draw.circle(screen, CYAN, (ph_x, SB_Y + SB_H // 2), 8, 2)

    # Frame counter
    cur_pts = int(rs.position)
    total_pts = max(len(rs.trail) - 1, 1)
    ts_r = f_hud.render(f"{cur_pts} / {total_pts}  ({prog * 100:.0f}%)", True, (140, 165, 210))
    screen.blit(ts_r, (SB_LEFT, SB_Y + SB_H + 5))

    # Transport buttons
    BTN_Y = BAR_Y + 40
    BTN_H = 26
    PAD = 8
    bx = PAD

    def _btn(label, w, highlight=False):
        nonlocal bx
        active = ss.replay_free_play and highlight
        col_b = CYAN if active else GREEN if ss.replay_free_play else (55, 60, 80)
        rect = pygame.Rect(bx, BTN_Y, w, BTN_H)
        bg_b = pygame.Surface((w, BTN_H), pygame.SRCALPHA)
        bg_b.fill((0, 60, 90, 200) if active else (18, 20, 38, 200))
        screen.blit(bg_b, rect.topleft)
        pygame.draw.rect(screen, col_b, rect, 1, border_radius=4)
        lr = f_hud.render(label, True, col_b)
        screen.blit(lr, (rect.centerx - lr.get_width() // 2, rect.centery - lr.get_height() // 2))
        bx += w + PAD
        return rect

    replay_ui_rects["rewind"] = _btn("\u25c0\u25c0 -30", 62)
    replay_ui_rects["playpause"] = _btn("\u25b6" if rs.paused else "\u23f8", 36, highlight=True)
    replay_ui_rects["ff"] = _btn("+30 \u25b6\u25b6", 62)

    # Speed selector
    SPD_W = 110
    SPD_H = 26
    SPD_X = scr_w - SPD_W - 10
    SPD_Y = BAR_Y + 40
    spd_rect = pygame.Rect(SPD_X, SPD_Y, SPD_W, SPD_H)
    spd_bg = pygame.Surface((SPD_W, SPD_H), pygame.SRCALPHA)
    spd_bg.fill((0, 35, 60, 220))
    screen.blit(spd_bg, (SPD_X, SPD_Y))
    pygame.draw.rect(screen, CYAN, spd_rect, 1, border_radius=4)
    spd_lbl = f_hud.render(f"SPEED  {rs.speed:.2f}x  \u25b2\u25bc", True, CYAN)
    screen.blit(spd_lbl, (SPD_X + SPD_W // 2 - spd_lbl.get_width() // 2,
                           SPD_Y + SPD_H // 2 - spd_lbl.get_height() // 2))
    replay_ui_rects["speed"] = spd_rect

    # Title
    fp_tag = "  FREE PLAY" if ss.replay_free_play else ""
    p_mark = "  \u23f8" if rs.paused else ""
    title_r = f_small.render(f"\u25b6  MISSION REPLAY{fp_tag}{p_mark}",
                              True, YELLOW if rs.paused else CYAN)
    screen.blit(title_r, (scr_w // 2 - title_r.get_width() // 2, BAR_Y + 4))

    return replay_ui_rects


# ═══════════════════════════════════════════════════════════════════
# POST REPLAY
# ═══════════════════════════════════════════════════════════════════

def draw_post_replay(screen, ss, fonts):
    """Draw the post-replay summary screen."""
    scr_w, scr_h = screen.get_size()
    f_title = fonts['title']
    f_small = fonts['small']

    screen.fill((5, 5, 18))

    title = f_title.render("REPLAY COMPLETE", True, CYAN)
    screen.blit(title, (scr_w // 2 - title.get_width() // 2, scr_h // 3))

    opts = f_small.render("[R] Replay Again    [ESC] Menu", True, GRAY)
    screen.blit(opts, (scr_w // 2 - opts.get_width() // 2, scr_h // 2))
