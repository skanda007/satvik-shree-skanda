#!/usr/bin/env python3
"""
GPS-Free Drone Navigation Simulation — Main Entry Point (MVC Architecture).

This is the thin launcher that wires together the three MVC layers:
  - Simulation (Model):   simulation.core.SimulationEngine
  - Rendering  (View):    rendering.* + ui.boxes.*
  - UI/Layout  (Controller): ui.manager.UIManager

Original monolithic version preserved as drone_nav_legacy.py.
"""

import os
import sys
import math
import time
import json

import pygame
import numpy as np
import cv2

# ── MVC Imports ────────────────────────────────────────────────────
from constants import *
from utils import clamp, euclidean_dist, try_clipboard_paste

from simulation.core import SimulationState, SimulationEngine
from simulation.pathfinding import build_knn_graph, a_star
from simulation.intelligence import ReplaySystem

from rendering.panel_renderers import render_status_banner
from rendering.pipeline import CoordinateTransformer

from ui.manager import UIManager
from ui.boxes import (
    MapBox, MinimapBox, POVBox, TelemetryBox, PerformanceBox,
    DecisionBox, ConfidenceBox, ProcessLogBox, CompassBox,
    IntelligenceBox, HUDBox,
)
from ui.screens import (
    draw_loading, draw_mode_select, draw_node_marking,
    draw_settings, draw_mission_complete, draw_replay, draw_post_replay,
)


# ═══════════════════════════════════════════════════════════════════
# PYGAME SURFACE HELPERS
# ═══════════════════════════════════════════════════════════════════

def make_sat_surface(sat_rgb):
    """Create a pygame Surface from the RGB numpy array."""
    if sat_rgb is None:
        return None
    try:
        transposed = np.transpose(sat_rgb, (1, 0, 2))
        return pygame.surfarray.make_surface(transposed)
    except Exception:
        return None


def compute_reveal_surface(ss, sat_surface):
    """Compose the fog-of-war reveal surface from sat_rgb + dark_image + reveal_mask."""
    if ss.sat_rgb is None or ss.dark_image is None or ss.reveal_mask is None:
        return sat_surface

    mask_3c = np.stack([ss.reveal_mask] * 3, axis=-1).astype(np.float32) / 255.0
    blended = (ss.sat_rgb.astype(np.float32) * mask_3c +
               ss.dark_image.astype(np.float32) * (1.0 - mask_3c))
    blended = blended.astype(np.uint8)
    try:
        transposed = np.transpose(blended, (1, 0, 2))
        return pygame.surfarray.make_surface(transposed)
    except Exception:
        return sat_surface


def compute_minimap_surface(sat_surface, minimap_w=180):
    """Create a scaled-down minimap surface."""
    if sat_surface is None:
        return None, 0
    sw, sh = sat_surface.get_size()
    if sw == 0:
        return None, 0
    ratio = sh / sw
    mh = int(minimap_w * ratio)
    try:
        return pygame.transform.smoothscale(sat_surface, (minimap_w, mh)), mh
    except Exception:
        return None, 0


# ═══════════════════════════════════════════════════════════════════
# CENTRALIZED DRAG-AND-DROP HANDLER
# ═══════════════════════════════════════════════════════════════════

def handle_file_drop(file_path, ss, engine, ui_manager, sat_surface_holder):
    """Centralized handler for all drag-and-drop file inputs.

    Routes dropped files to the appropriate loader based on extension:
      • Image (.png, .jpg, .jpeg) → map loader + simulation reset
      • JSON  (.json)             → nodes loader OR layout loader

    Args:
        file_path: dropped file path
        ss: SimulationState
        engine: SimulationEngine
        ui_manager: UIManager
        sat_surface_holder: mutable list [sat_surface] — for updating the pygame surface
    """
    if not file_path:
        ss.set_status("Empty file path", RED)
        return

    file_path = file_path.strip().strip('"').strip("'")

    if not os.path.isfile(file_path):
        ss.set_status("File not found", RED)
        ss.set_banner("FILE NOT FOUND", RED)
        return

    ext = os.path.splitext(file_path)[1].lower()

    # ━━━ IMAGE → Map Loader ━━━
    if ext in ('.png', '.jpg', '.jpeg'):
        ss.set_status("Loading map…", CYAN)
        ss.set_banner("LOADING MAP…", CYAN)
        ss.add_log(f"Drop: loading {os.path.basename(file_path)}", CYAN)

        try:
            ok, msg = engine.load_cv_image(file_path)
        except Exception as e:
            ss.set_status(f"Image load crashed: {e}", RED)
            ss.set_banner("IMAGE LOAD FAILED", RED)
            return

        if not ok:
            ss.set_status(f"Image failed: {msg}", RED)
            ss.set_banner("IMAGE LOAD FAILED", RED)
            return

        # Build pygame surface
        sat_surface_holder[0] = make_sat_surface(ss.sat_rgb)

        # Reset simulation
        ss.nodes.clear()
        ss.node_types.clear()
        ss.source_id = None
        ss.dest_id = None
        ss.node_ctr = 0
        ss.graph.clear()
        ss.path.clear()
        ss.path_idx = 0
        ss.blocked.clear()
        ss.confirmed.clear()
        ss.skipped.clear()
        ss.feat_ext = None
        ss.matcher = None
        ss.localizer = None
        ss.planner = None
        ss.drone = None
        ss.confidence = 0.0
        ss.match_scores = {}
        ss.match_retries = 0
        ss.heatmap = None
        ss.failure_predictor = None
        ss.decision_explainer.clear()
        ss.learning_memory.failed_regions.clear()
        ss.learning_memory._frame = 0
        ss.replay_system.trail.clear()
        ss.replay_system.confs.clear()
        ss.replay_system.events.clear()
        ss.replay_system.position = 0.0

        ss.state = STATE_MODE_SELECT
        ss.set_status(msg, GREEN)
        ss.set_banner("MAP LOADED", GREEN)
        ss.add_log(f"Map loaded: {os.path.basename(file_path)}", GREEN)
        ss.decision_explainer.add(f"New map: {os.path.basename(file_path)}", CYAN)
        return

    # ━━━ JSON → Nodes or Layout ━━━
    if ext == '.json':
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            ss.set_status(f"Invalid JSON syntax: {e}", RED)
            ss.set_banner("INVALID JSON", RED)
            return
        except (IOError, OSError) as e:
            ss.set_status(f"Cannot read file: {e}", RED)
            return

        if not isinstance(data, dict):
            ss.set_status("JSON must be a dictionary", RED)
            return

        # ── Nodes JSON ──
        if "nodes" in data and isinstance(data["nodes"], dict):
            try:
                raw_nodes = data["nodes"]
                if len(raw_nodes) == 0:
                    ss.set_status("Nodes file is empty", RED)
                    return

                new_nodes = {}
                for k, v in raw_nodes.items():
                    nid = int(k)
                    if not isinstance(v, (list, tuple)) or len(v) < 2:
                        ss.set_status(f"Invalid node data for ID {k}", RED)
                        return
                    new_nodes[nid] = (float(v[0]), float(v[1]))

                new_types = {}
                raw_types = data.get("types", {})
                if isinstance(raw_types, dict):
                    for k, v in raw_types.items():
                        new_types[int(k)] = str(v)

                new_source = data.get("source")
                new_dest = data.get("destination")
                if new_source is not None and new_source not in new_nodes:
                    new_source = None
                if new_dest is not None and new_dest not in new_nodes:
                    new_dest = None

                # Apply
                ss.nodes.clear()
                ss.nodes.update(new_nodes)
                ss.node_types.clear()
                ss.node_types.update(new_types)
                ss.source_id = new_source
                ss.dest_id = new_dest
                ss.node_ctr = max(new_nodes.keys()) + 1 if new_nodes else 0
                ss.graph.clear()
                ss.path.clear()
                ss.path_idx = 0
                ss.blocked.clear()
                ss.confirmed.clear()
                ss.skipped.clear()
                ss.feat_ext = None
                ss.matcher = None
                ss.localizer = None
                ss.planner = None
                ss.drone = None
                ss.confidence = 0.0

                if "nav_mode" in data:
                    nm = data["nav_mode"]
                    if nm in (NAV_MODE_MANUAL, NAV_MODE_ASTAR):
                        ss.nav_mode = nm

                n_count = len(new_nodes)
                if sat_surface_holder[0] is not None:
                    ss.state = STATE_NODE_MARKING
                    ss.set_status(f"Loaded {n_count} nodes", GREEN)
                    ss.set_banner(f"{n_count} NODES LOADED", GREEN)
                else:
                    ss.set_status(f"Loaded {n_count} nodes — drop a map image to continue", YELLOW)
                    ss.set_banner(f"{n_count} NODES LOADED — NEED MAP", YELLOW)

                ss.add_log(f"Nodes loaded: {n_count}", GREEN)
                ss.decision_explainer.add(f"Nodes loaded ({n_count})", CYAN)
                return
            except (ValueError, TypeError, KeyError) as e:
                ss.set_status(f"Nodes parse error: {e}", RED)
                ss.set_banner("INVALID NODES FILE", RED)
                return

        # ── Layout JSON ──
        is_layout = False
        layout_keys = ("pin_x_pct", "x_pct", "pin_w_pct", "w_pct",
                       "x", "y", "w", "h", "is_pinned")
        for key, val in data.items():
            if key.startswith("_"):
                continue
            if isinstance(val, dict) and any(k in val for k in layout_keys):
                is_layout = True
                break

        if is_layout:
            try:
                ok = ui_manager.load_layout(file_path)
                if ok:
                    ui_manager.resolve_collisions()
                    ss.set_status(f"Layout restored from {os.path.basename(file_path)}", GREEN)
                    ss.set_banner("LAYOUT RESTORED", GREEN)
                else:
                    ss.set_status("Layout load failed — using defaults", YELLOW)
                return
            except Exception as e:
                ss.set_status(f"Layout error: {e}", RED)
                return

        ss.set_status("Unrecognized JSON format", YELLOW)
        ss.set_banner("UNKNOWN JSON FORMAT", YELLOW)
        return

    # ━━━ Unsupported ━━━
    ss.set_status(f"Unsupported file type: {ext}", RED)
    ss.set_banner("UNSUPPORTED FILE TYPE", RED)


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    pygame.init()
    pygame.display.set_caption("GPS-Free Drone Navigation — Adaptive Visual Localization")

    scr_w, scr_h = 1280, 720
    screen = pygame.display.set_mode((scr_w, scr_h), pygame.RESIZABLE)
    clock = pygame.time.Clock()

    # ── Fonts ──────────────────────────────────────────────────────
    try:
        f_hud = pygame.font.SysFont("consolas", 12)
        f_small = pygame.font.SysFont("consolas", 15)
        f_large = pygame.font.SysFont("consolas", 20)
        f_title = pygame.font.SysFont("consolas", 24, bold=True)
    except Exception:
        f_hud = pygame.font.SysFont(None, 14)
        f_small = pygame.font.SysFont(None, 17)
        f_large = pygame.font.SysFont(None, 22)
        f_title = pygame.font.SysFont(None, 26, bold=True)

    fonts = {'hud': f_hud, 'small': f_small, 'large': f_large, 'title': f_title}

    # ── Simulation State & Engine ──────────────────────────────────
    ss = SimulationState()
    engine = SimulationEngine(ss)

    # ── UI Manager & Boxes ─────────────────────────────────────────
    ui_mgr = UIManager()
    ui_mgr.update_screen_size(scr_w, scr_h)

    map_box = MapBox()
    minimap_box = MinimapBox()
    pov_box = POVBox()
    telemetry_box = TelemetryBox()
    perf_box = PerformanceBox()
    decision_box = DecisionBox()
    confidence_box = ConfidenceBox()
    log_box = ProcessLogBox()
    compass_box = CompassBox()
    intel_box = IntelligenceBox()
    hud_box = HUDBox()

    for box in [map_box, minimap_box, pov_box, telemetry_box, perf_box,
                decision_box, confidence_box, log_box, compass_box,
                intel_box, hud_box]:
        ui_mgr.register(box)

    # Layout persistence
    layout_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layout.json")
    if os.path.isfile(layout_path):
        ui_mgr.load_layout(layout_path, scr_w, scr_h)
    ui_mgr.update_all_layouts()

    # ── Pygame surfaces ────────────────────────────────────────────
    sat_surface_holder = [None]    # mutable holder for drag-drop updates
    reveal_surface_cache = [None]
    minimap_surf_holder = [None, 0]  # [surface, height]

    # ── Screen state ───────────────────────────────────────────────
    mode_select_settings_rect = None
    settings_btn_rects = {}
    node_marking_map_rect = None
    replay_ui_rects = {}
    ui_scale = 1.0

    # ════════════════════════════════════════════════════════════════
    # MAIN LOOP
    # ════════════════════════════════════════════════════════════════

    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        ss.frame_time_ms = dt * 1000.0

        # FPS history
        ss.fps_history.append(clock.get_fps())
        if len(ss.fps_history) > 60:
            ss.fps_history.pop(0)

        # ── 1. Update Simulation ───────────────────────────────────
        engine.update(dt)

        # Update surfaces if needed
        if ss.sat_rgb is not None and sat_surface_holder[0] is None:
            sat_surface_holder[0] = make_sat_surface(ss.sat_rgb)

        if ss.state == STATE_NAVIGATING and ss.reveal_dirty:
            reveal_surface_cache[0] = compute_reveal_surface(ss, sat_surface_holder[0])
            ss.reveal_dirty = False

        if sat_surface_holder[0] is not None and minimap_surf_holder[0] is None:
            minimap_surf_holder[0], minimap_surf_holder[1] = compute_minimap_surface(
                sat_surface_holder[0], MINIMAP_W
            )

        # Feed surfaces to boxes
        map_box.set_sat_surface(sat_surface_holder[0])
        map_box.set_reveal_cache(reveal_surface_cache[0])
        map_box.set_minimap_surf(minimap_surf_holder[0])
        minimap_box.set_minimap_surf(minimap_surf_holder[0])

        # ── 2. Process Input ───────────────────────────────────────
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False

            # Window resize
            elif ev.type == pygame.VIDEORESIZE:
                if not ss.is_fullscreen:
                    scr_w = max(MIN_WINDOW_W, ev.w)
                    scr_h = max(MIN_WINDOW_H, ev.h)
                    screen = pygame.display.set_mode((scr_w, scr_h), pygame.RESIZABLE)
                    ui_mgr.update_screen_size(scr_w, scr_h)
                    ui_mgr.update_all_layouts()
                    ss.set_status(f"Window: {scr_w}×{scr_h}", CYAN)

            # Drag & drop — centralized handler (all states)
            elif ev.type == pygame.DROPFILE if hasattr(pygame, "DROPFILE") else -1:
                handle_file_drop(ev.file, ss, engine, ui_mgr, sat_surface_holder)

            # Keyboard
            elif ev.type == pygame.KEYDOWN:
                # Global: F11
                if ev.key == pygame.K_F11:
                    ss.is_fullscreen = not ss.is_fullscreen
                    if ss.is_fullscreen:
                        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                        scr_w, scr_h = screen.get_size()
                    else:
                        scr_w, scr_h = max(MIN_WINDOW_W, 1200), max(MIN_WINDOW_H, 800)
                        screen = pygame.display.set_mode((scr_w, scr_h), pygame.RESIZABLE)
                    ui_mgr.update_screen_size(scr_w, scr_h)
                    ui_mgr.update_all_layouts()
                    ss.set_status(f"{'Fullscreen' if ss.is_fullscreen else 'Windowed'} ({scr_w}×{scr_h})", CYAN)

                elif ss.state == STATE_LOADING:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_s:
                        ss.state = STATE_SETTINGS
                    elif ev.key == pygame.K_RETURN:
                        fp = ss.input_text.strip().strip('"').strip("'")
                        if fp and os.path.isfile(fp):
                            ok, msg = engine.load_cv_image(fp)
                            ss.set_status(msg, GREEN if ok else RED)
                            if ok:
                                sat_surface_holder[0] = make_sat_surface(ss.sat_rgb)
                                ss.state = STATE_MODE_SELECT
                        elif fp:
                            ss.set_status("File not found!", RED)
                    elif ev.key == pygame.K_BACKSPACE:
                        ss.input_text = ss.input_text[:-1]
                    elif ev.key == pygame.K_v and (ev.mod & pygame.KMOD_CTRL):
                        clip = try_clipboard_paste()
                        if clip:
                            ss.input_text += clip

                elif ss.state == STATE_MODE_SELECT:
                    if ev.key == pygame.K_ESCAPE:
                        ss.state = STATE_LOADING
                    elif ev.key == pygame.K_1:
                        ss.nav_mode = NAV_MODE_MANUAL
                    elif ev.key == pygame.K_2:
                        ss.nav_mode = NAV_MODE_ASTAR
                    elif ev.key == pygame.K_s:
                        ss.state = STATE_SETTINGS
                    elif ev.key == pygame.K_RETURN:
                        ss.state = STATE_NODE_MARKING
                        ss.set_status(f"Mode: {ss.nav_mode} — Place nodes now", GREEN)

                elif ss.state == STATE_SETTINGS:
                    if ev.key == pygame.K_ESCAPE:
                        ss.state = STATE_LOADING
                        ui_mgr.layout_mode = False
                    elif ev.key == pygame.K_l:
                        ui_mgr.layout_mode = not ui_mgr.layout_mode
                    elif ev.key == pygame.K_s:
                        ok = ui_mgr.save_layout(layout_path)
                        ss.settings_save_msg = f"Layout saved → {os.path.basename(layout_path)}" if ok else "Save failed"
                        ss.settings_save_msg_timer = 3.0

                elif ss.state == STATE_NODE_MARKING:
                    if ev.key == pygame.K_ESCAPE:
                        ss.state = STATE_LOADING
                    elif ev.key == pygame.K_d and ss.node_ctr > 0:
                        last = ss.node_ctr - 1
                        if last in ss.nodes:
                            if ss.dest_id is not None and ss.dest_id in ss.node_types:
                                ss.node_types[ss.dest_id] = "normal"
                            ss.dest_id = last
                            ss.node_types[last] = "dest"
                            ss.set_status(f"Node {last} → DESTINATION", RED)
                    elif ev.key == pygame.K_g:
                        ss.show_grid = not ss.show_grid
                    elif ev.key == pygame.K_e:
                        ss.edge_snap = not ss.edge_snap
                    elif ev.key == pygame.K_s:
                        if len(ss.nodes) < 2:
                            ss.set_status("Need at least 2 nodes!", RED)
                        elif ss.source_id is None:
                            ss.set_status("No source node (first node is source)", RED)
                        elif ss.dest_id is None:
                            ss.set_status("No destination! Press D after placing last node", RED)
                        elif ss.source_id == ss.dest_id:
                            ss.set_status("Source and destination are the same!", RED)
                        else:
                            # Save nodes
                            try:
                                sd = {
                                    "nodes": {str(k): list(v) for k, v in ss.nodes.items()},
                                    "source": ss.source_id,
                                    "destination": ss.dest_id,
                                    "types": {str(k): v for k, v in ss.node_types.items()},
                                    "nav_mode": ss.nav_mode,
                                }
                                sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nodes.json")
                                with open(sp, "w") as f:
                                    json.dump(sd, f, indent=2)
                            except Exception:
                                pass

                            result = engine.start_navigation()
                            if result is not False:
                                # Rebuild surfaces
                                minimap_surf_holder[0], minimap_surf_holder[1] = compute_minimap_surface(
                                    sat_surface_holder[0], MINIMAP_W)
                                ss.set_status(f"Navigation started ({ss.nav_mode})", GREEN)

                elif ss.state == STATE_NAVIGATING:
                    if ev.key == pygame.K_ESCAPE:
                        ss.state = STATE_LOADING
                        ss.set_status("Navigation aborted", YELLOW)
                    elif ev.key == pygame.K_m:
                        ss.accurate_mode = not ss.accurate_mode
                    elif ev.key == pygame.K_t:
                        ss.show_true_pos = not ss.show_true_pos
                    elif ev.key == pygame.K_v:
                        new_mode = ss.vision_degradation.cycle()
                        ss.set_banner(f"VISION MODE: {new_mode}", YELLOW)
                    elif ev.key == pygame.K_f:
                        ss.is_fullscreen = not ss.is_fullscreen
                        if ss.is_fullscreen:
                            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                            scr_w, scr_h = screen.get_size()
                        else:
                            scr_w, scr_h = max(MIN_WINDOW_W, 1200), max(MIN_WINDOW_H, 800)
                            screen = pygame.display.set_mode((scr_w, scr_h), pygame.RESIZABLE)
                        ui_mgr.update_screen_size(scr_w, scr_h)
                        ui_mgr.update_all_layouts()
                    elif ev.key == pygame.K_l:
                        if ui_mgr.save_layout(layout_path):
                            ss.set_status("UI layout saved", GREEN)

                elif ss.state == STATE_MISSION_COMPLETE:
                    if ev.key == pygame.K_ESCAPE:
                        ss.state = STATE_LOADING
                    elif ev.key == pygame.K_r:
                        ss.state = STATE_REPLAY
                        ss.replay_system.reset()
                        ss.replay_done = False

                elif ss.state == STATE_POST_REPLAY:
                    if ev.key == pygame.K_ESCAPE:
                        ss.state = STATE_LOADING
                        ss.replay_zoom = 1.0
                        ss.replay_pan_x = ss.replay_pan_y = 0.0
                    elif ev.key == pygame.K_r:
                        ss.state = STATE_REPLAY
                        ss.replay_system.reset()

                elif ss.state == STATE_REPLAY:
                    if ev.key == pygame.K_ESCAPE:
                        ss.state = STATE_LOADING
                        ss.replay_zoom = 1.0
                        ss.replay_pan_x = ss.replay_pan_y = 0.0
                    elif ev.key == pygame.K_f:
                        ss.replay_free_play = not ss.replay_free_play
                        ss.replay_system.paused = ss.replay_free_play
                    elif ev.key == pygame.K_SPACE and ss.replay_free_play:
                        ss.replay_system.toggle_pause()
                    elif ev.key == pygame.K_LEFT and ss.replay_free_play:
                        ss.replay_system.seek(-30)
                    elif ev.key == pygame.K_RIGHT and ss.replay_free_play:
                        ss.replay_system.seek(30)
                    elif ev.key == pygame.K_COMMA:
                        ss.replay_system.cycle_speed(-1)
                    elif ev.key == pygame.K_PERIOD:
                        ss.replay_system.cycle_speed(1)

            # Text input
            elif ev.type == pygame.TEXTINPUT if hasattr(pygame, "TEXTINPUT") else -1:
                if ss.state == STATE_LOADING:
                    ss.input_text += ev.text
                    ss.input_active = True

            # Mouse button down
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                # In navigation, UIManager handles layout drag
                if ss.state == STATE_NAVIGATING and ev.button == 1:
                    ui_mgr.handle_event(ev)

                elif ss.state == STATE_NODE_MARKING and ev.button == 1:
                    mx, my = ev.pos
                    mr = node_marking_map_rect
                    if mr and mr.w > 0 and mr.h > 0 and mr.collidepoint(mx, my):
                        img_mx = int((mx - mr.x) / mr.w * ss.img_w)
                        img_my = int((my - mr.y) / mr.h * ss.img_h)
                        pos = (img_mx, img_my)
                        nid = ss.node_ctr
                        ss.nodes[nid] = pos
                        if ss.node_ctr == 0:
                            ss.node_types[nid] = "source"
                            ss.source_id = nid
                            ss.set_status(f"Node {nid} placed (SOURCE)", GREEN)
                        else:
                            ss.node_types[nid] = "normal"
                            ss.set_status(f"Node {nid} placed", WHITE)
                        ss.node_ctr += 1

                elif ss.state == STATE_NODE_MARKING and ev.button == 3:
                    if ss.node_ctr > 0:
                        last = ss.node_ctr - 1
                        if last in ss.nodes:
                            if last == ss.source_id:
                                ss.source_id = None
                            if last == ss.dest_id:
                                ss.dest_id = None
                            del ss.nodes[last]
                            if last in ss.node_types:
                                del ss.node_types[last]
                            ss.node_ctr -= 1
                            ss.set_status(f"Node {last} removed", ORANGE)

                elif ss.state == STATE_SETTINGS and ev.button == 1:
                    mx, my = ev.pos
                    consumed = ui_mgr.handle_event(ev)
                    if not consumed:
                        for btn_key, btn_rect in settings_btn_rects.items():
                            if btn_rect.collidepoint(mx, my):
                                if btn_key == "toggle_layout":
                                    ui_mgr.layout_mode = not ui_mgr.layout_mode
                                elif btn_key == "save":
                                    ok = ui_mgr.save_layout(layout_path)
                                    ss.settings_save_msg = f"Layout saved → {os.path.basename(layout_path)}" if ok else "Save failed"
                                    ss.settings_save_msg_timer = 3.0
                                elif btn_key.startswith("pin_"):
                                    wid = btn_key[4:]
                                    w = ui_mgr.get(wid)
                                    if w:
                                        w.is_pinned = not w.is_pinned
                                elif btn_key.startswith("vis_"):
                                    wid = btn_key[4:]
                                    w = ui_mgr.get(wid)
                                    if w:
                                        w.is_visible = not w.is_visible
                                break

                elif ss.state == STATE_LOADING and ev.button == 1:
                    ss.input_active = True
                    if mode_select_settings_rect and mode_select_settings_rect.collidepoint(ev.pos):
                        ss.state = STATE_SETTINGS

                elif ss.state == STATE_MODE_SELECT and ev.button == 1:
                    if mode_select_settings_rect and mode_select_settings_rect.collidepoint(ev.pos):
                        ss.state = STATE_SETTINGS

                elif ss.state == STATE_REPLAY and ev.button == 1:
                    mx, my = ev.pos
                    fp_r = replay_ui_rects.get("free_play")
                    if fp_r and fp_r.collidepoint(mx, my):
                        ss.replay_free_play = not ss.replay_free_play
                        ss.replay_system.paused = ss.replay_free_play
                    elif replay_ui_rects.get("playpause", pygame.Rect(0, 0, 0, 0)).collidepoint(mx, my):
                        if ss.replay_free_play:
                            ss.replay_system.toggle_pause()
                    elif replay_ui_rects.get("rewind", pygame.Rect(0, 0, 0, 0)).collidepoint(mx, my):
                        if ss.replay_free_play:
                            ss.replay_system.seek(-30)
                    elif replay_ui_rects.get("ff", pygame.Rect(0, 0, 0, 0)).collidepoint(mx, my):
                        if ss.replay_free_play:
                            ss.replay_system.seek(30)
                    elif replay_ui_rects.get("speed", pygame.Rect(0, 0, 0, 0)).collidepoint(mx, my):
                        ss.replay_system.cycle_speed(1)
                    else:
                        sb = replay_ui_rects.get("seekbar")
                        if sb and sb.inflate(0, 20).collidepoint(mx, my):
                            ss.replay_dragging_seekbar = True
                            progress = (mx - sb.x) / max(sb.w, 1)
                            ss.replay_system.seek_to(clamp(progress, 0.0, 1.0))

            elif ev.type == pygame.MOUSEBUTTONUP:
                ui_mgr.handle_event(ev)
                if ev.button == 1:
                    ss.replay_dragging_seekbar = False

            elif ev.type == pygame.MOUSEWHEEL:
                if ss.state == STATE_REPLAY and ss.replay_free_play:
                    mx, my = pygame.mouse.get_pos()
                    map_mx = mx / ss.replay_zoom + ss.replay_pan_x
                    map_my = my / ss.replay_zoom + ss.replay_pan_y
                    factor = 1.15 if ev.y > 0 else (1.0 / 1.15)
                    new_zoom = clamp(ss.replay_zoom * factor, 1.0, 4.0)
                    ss.replay_pan_x = map_mx - mx / new_zoom
                    ss.replay_pan_y = map_my - my / new_zoom
                    ss.replay_zoom = new_zoom
                    if ss.replay_zoom <= 1.01:
                        ss.replay_pan_x = ss.replay_pan_y = 0.0
                    else:
                        max_px = max(0, ss.img_w - scr_w / ss.replay_zoom)
                        max_py = max(0, ss.img_h - scr_h / ss.replay_zoom)
                        ss.replay_pan_x = clamp(ss.replay_pan_x, 0, max_px)
                        ss.replay_pan_y = clamp(ss.replay_pan_y, 0, max_py)

            elif ev.type == pygame.MOUSEMOTION:
                if ss.state in (STATE_NAVIGATING, STATE_SETTINGS):
                    ui_mgr.handle_event(ev)
                elif ss.state == STATE_REPLAY and ss.replay_dragging_seekbar:
                    sb = replay_ui_rects.get("seekbar")
                    if sb:
                        progress = (ev.pos[0] - sb.x) / max(sb.w, 1)
                        ss.replay_system.seek_to(clamp(progress, 0.0, 1.0))
                elif ss.state == STATE_REPLAY and ss.replay_free_play and ss.replay_zoom > 1.01:
                    btns = pygame.mouse.get_pressed()
                    if btns[1]:
                        ss.replay_pan_x -= ev.rel[0] / ss.replay_zoom
                        ss.replay_pan_y -= ev.rel[1] / ss.replay_zoom
                        max_px = max(0, ss.img_w - scr_w / ss.replay_zoom)
                        max_py = max(0, ss.img_h - scr_h / ss.replay_zoom)
                        ss.replay_pan_x = clamp(ss.replay_pan_x, 0, max_px)
                        ss.replay_pan_y = clamp(ss.replay_pan_y, 0, max_py)

        # ── 3. Render ──────────────────────────────────────────────
        if ss.state == STATE_LOADING:
            mode_select_settings_rect = draw_loading(screen, ss, fonts)

        elif ss.state == STATE_MODE_SELECT:
            mode_select_settings_rect = draw_mode_select(screen, ss, fonts)

        elif ss.state == STATE_NODE_MARKING:
            node_marking_map_rect = draw_node_marking(screen, ss, fonts, sat_surface_holder[0])

        elif ss.state == STATE_SETTINGS:
            settings_btn_rects = draw_settings(screen, ss, fonts, ui_mgr)

        elif ss.state == STATE_NAVIGATING:
            # The UIManager pipeline handles everything
            ui_mgr.render_frame(screen, ss, fonts, clock=clock)
            # Status banner on top
            render_status_banner(screen, ss, fonts)

        elif ss.state == STATE_MISSION_COMPLETE:
            draw_mission_complete(screen, ss, fonts)

        elif ss.state == STATE_REPLAY:
            if not ss.replay_free_play or not ss.replay_system.paused:
                finished = ss.replay_system.advance(dt)
                if finished and not ss.replay_free_play:
                    ss.replay_free_play = True
                    ss.replay_system.paused = True
                    ss.replay_system.seek_to(0.0)
                    ss.set_banner("REPLAY COMPLETE — FREE PLAY ACTIVE", CYAN)
            replay_ui_rects = draw_replay(screen, ss, fonts, sat_surface_holder[0]) or {}

        elif ss.state == STATE_POST_REPLAY:
            draw_post_replay(screen, ss, fonts)

        pygame.display.flip()

    pygame.quit()
    sys.exit(0)


# ═══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
