"""
UIManager — orchestrates the rendering pipeline, layout, and input dispatch.

Rendering pipeline (per frame):
  1. Sort boxes by z_index (ascending)
  2. For each visible box:
     a. update_layout()
     b. render() to internal surface
     c. Blit internal surface to screen
  3. (Optional) draw layout overlays if in edit mode
"""

import json
import os

import pygame

from utils import clamp
from constants import BACKGROUND_COLOR


class UIManager:
    """Central layout + render orchestrator for all UIBox panels."""

    def __init__(self):
        self.boxes = []                # list of UIBox instances
        self._box_map = {}             # box_id → UIBox (fast lookup)
        self.layout_mode = False       # True = layout editing mode
        self._dragging_box = None
        self._resizing_box = None
        self._drag_offset = (0, 0)
        self.screen_w = 1280
        self.screen_h = 720

    # ── Registration ───────────────────────────────────────────────

    def register(self, box):
        """Register a UIBox. Overwrites if same box_id exists."""
        # Remove existing with same id
        self.boxes = [b for b in self.boxes if b.box_id != box.box_id]
        self.boxes.append(box)
        self._box_map[box.box_id] = box

    def get(self, box_id):
        """Get a UIBox by id, or None."""
        return self._box_map.get(box_id)

    # ── Layout ─────────────────────────────────────────────────────

    def update_screen_size(self, w, h):
        """Update stored screen size."""
        self.screen_w = max(w, 1)
        self.screen_h = max(h, 1)

    def update_all_layouts(self):
        """Recalculate all box pixel rects from their percentages."""
        for box in self.boxes:
            box.update_layout(self.screen_w, self.screen_h)

    # ── Render pipeline ────────────────────────────────────────────

    def render_frame(self, screen, ss, fonts, clock=None, **kwargs):
        """THE rendering pipeline — called once per frame.

        1. Clear screen
        2. Sort by z_index (ascending → lowest z draws first)
        3. For each visible box: update_layout, render, blit
        4. Draw layout overlays if editing
        """
        # 1. Clear
        screen.fill(BACKGROUND_COLOR)

        # 2. Sort
        sorted_boxes = sorted(self.boxes, key=lambda b: b.z_index)

        # 3. Render + blit
        for box in sorted_boxes:
            if not box.is_visible:
                continue

            box.update_layout(self.screen_w, self.screen_h)
            box.render(ss, fonts, clock=clock,
                       screen_w=self.screen_w, screen_h=self.screen_h, **kwargs)

            surf = box.get_surface()
            if surf is not None:
                screen.blit(surf, (box.pixel_x, box.pixel_y))

        # 4. Layout mode overlays
        if self.layout_mode:
            for box in sorted_boxes:
                if box.is_visible:
                    box.draw_layout_overlay(screen)

    # ── Input dispatch ─────────────────────────────────────────────

    def handle_event(self, event):
        """Dispatch event to boxes in descending z_index order.

        Returns True if consumed by a UIBox.
        In layout mode, handles drag/resize for all boxes.
        """
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            return self._handle_mouse_down(mx, my)

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            return self._handle_mouse_up()

        elif event.type == pygame.MOUSEMOTION:
            return self._handle_mouse_move(*event.pos)

        # Dispatch to boxes (highest z first)
        for box in sorted(self.boxes, key=lambda b: -b.z_index):
            if not box.is_visible:
                continue
            if hasattr(event, 'pos') and not box.contains_point(*event.pos):
                continue
            if box.handle_event(event):
                return True

        return False

    def _handle_mouse_down(self, mx, my):
        """Start drag or resize in layout mode."""
        if not self.layout_mode:
            return False

        # Check boxes in reverse z order (highest first)
        for box in sorted(self.boxes, key=lambda b: -b.z_index):
            if not box.is_visible:
                continue
            if not box.contains_point(mx, my):
                continue

            # Check resize handle (bottom-right 14x14 corner)
            handle_sz = 14
            if (mx >= box.pixel_x + box.pixel_w - handle_sz and
                    my >= box.pixel_y + box.pixel_h - handle_sz):
                self._resizing_box = box
                self._drag_offset = (mx - box.pixel_w, my - box.pixel_h)
                # Promote to top z
                max_z = max(b.z_index for b in self.boxes) + 1
                box.z_index = max_z
                return True

            # Start drag
            if not box.is_pinned:
                self._dragging_box = box
                self._drag_offset = (mx - box.pixel_x, my - box.pixel_y)
                # Promote to top z
                max_z = max(b.z_index for b in self.boxes) + 1
                box.z_index = max_z
                return True

        return False

    def _handle_mouse_up(self):
        """End drag/resize."""
        was_active = self._dragging_box is not None or self._resizing_box is not None
        self._dragging_box = None
        self._resizing_box = None
        return was_active

    def _handle_mouse_move(self, mx, my):
        """Update position/size while dragging/resizing."""
        if self._dragging_box:
            box = self._dragging_box
            new_x = mx - self._drag_offset[0]
            new_y = my - self._drag_offset[1]
            new_x = clamp(new_x, 0, self.screen_w - box.pixel_w)
            new_y = clamp(new_y, 0, self.screen_h - box.pixel_h)
            box.set_pixel_rect(new_x, new_y, box.pixel_w, box.pixel_h,
                               self.screen_w, self.screen_h)
            return True

        if self._resizing_box:
            box = self._resizing_box
            new_w = max(box.min_width, mx - box.pixel_x)
            new_h = max(box.min_height, my - box.pixel_y)
            new_w = min(new_w, self.screen_w - box.pixel_x)
            new_h = min(new_h, self.screen_h - box.pixel_y)
            box.set_pixel_rect(box.pixel_x, box.pixel_y, new_w, new_h,
                               self.screen_w, self.screen_h)
            return True

        return False

    # ── Persistence ────────────────────────────────────────────────

    def save_layout(self, filepath):
        """Save all box layouts to JSON. Returns True on success."""
        try:
            data = {}
            for box in self.boxes:
                data[box.box_id] = box.to_dict()
            data["_meta"] = {"screen_w": self.screen_w, "screen_h": self.screen_h}
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)
            return True
        except Exception:
            return False

    def load_layout(self, filepath, screen_w=None, screen_h=None):
        """Restore box layouts from JSON. Returns True on success.

        Validates all values. Falls back to defaults for invalid entries.
        Compatible with old pin_x_pct / pin_w_pct format.
        """
        if not os.path.isfile(filepath):
            return False
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return False

            for box in self.boxes:
                if box.box_id in data:
                    box.from_dict(data[box.box_id])

            if screen_w is not None:
                self.screen_w = screen_w
            if screen_h is not None:
                self.screen_h = screen_h

            self.update_all_layouts()
            return True
        except Exception:
            return False

    def resolve_collisions(self):
        """Simple collision avoidance — push overlapping boxes apart.

        Uses a single pass: if two boxes overlap more than 50%,
        the lower-z box gets nudged down.
        """
        sorted_boxes = sorted(self.boxes, key=lambda b: b.z_index)
        for i, a in enumerate(sorted_boxes):
            if not a.is_visible:
                continue
            for b in sorted_boxes[i + 1:]:
                if not b.is_visible:
                    continue
                # Check overlap
                r1 = pygame.Rect(a.pixel_x, a.pixel_y, a.pixel_w, a.pixel_h)
                r2 = pygame.Rect(b.pixel_x, b.pixel_y, b.pixel_w, b.pixel_h)
                if r1.colliderect(r2):
                    overlap = r1.clip(r2)
                    area_a = r1.w * r1.h
                    if area_a > 0 and (overlap.w * overlap.h) / area_a > 0.5:
                        # Nudge the lower-z box down
                        new_y = b.pixel_y + b.pixel_h + 4
                        new_y = min(new_y, self.screen_h - a.pixel_h)
                        a.set_pixel_rect(a.pixel_x, new_y, a.pixel_w, a.pixel_h,
                                         self.screen_w, self.screen_h)
