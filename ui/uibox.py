"""
UIBox — the mandatory base class for all dashboard panels.

Contract:
  - Percentage-based layout (x_pct, y_pct, w_pct, h_pct)
  - Internal surface (all rendering is clipped to bounds)
  - Dirty flag for selective redraw
  - Z-index for layered composition
  - Resolution-independent (update_layout recalculates pixel rects)
"""

import pygame

from utils import clamp
from constants import BACKGROUND_COLOR, PANEL_BG_RGBA, PANEL_ALPHA, DARK_CYAN


class UIBox:
    """Base class for all dashboard panels.

    Subclasses MUST override render() to draw their content onto self._surface.
    They may override handle_event() to consume input events.
    """

    def __init__(self, box_id, x_pct=0.0, y_pct=0.0, w_pct=0.2, h_pct=0.2,
                 min_width=80, min_height=40, z_index=0, visible=True):
        self.box_id = box_id

        # Layout (percentage of parent screen, 0.0–1.0)
        self.x_pct = clamp(x_pct, 0.0, 1.0)
        self.y_pct = clamp(y_pct, 0.0, 1.0)
        self.w_pct = clamp(w_pct, 0.01, 1.0)
        self.h_pct = clamp(h_pct, 0.01, 1.0)

        # Minimum absolute size
        self.min_width = min_width
        self.min_height = min_height

        # Layering
        self.z_index = z_index

        # Visibility
        self.is_visible = visible

        # Pinning (layout persistence)
        self.is_pinned = False

        # Computed pixel rect (set by update_layout)
        self.pixel_x = 0
        self.pixel_y = 0
        self.pixel_w = min_width
        self.pixel_h = min_height

        # Internal rendering surface
        self._surface = None
        self._dirty = True
        self._last_size = (0, 0)

        # Drag state (for layout edit mode)
        self._dragging = False
        self._resizing = False
        self._drag_offset = (0, 0)

    # ── Layout ─────────────────────────────────────────────────────

    def update_layout(self, screen_w, screen_h):
        """Recalculate pixel rect from percentage values.  Clamp to screen."""
        self.pixel_w = max(self.min_width, int(self.w_pct * screen_w))
        self.pixel_h = max(self.min_height, int(self.h_pct * screen_h))
        self.pixel_x = clamp(int(self.x_pct * screen_w), 0, max(0, screen_w - self.pixel_w))
        self.pixel_y = clamp(int(self.y_pct * screen_h), 0, max(0, screen_h - self.pixel_h))

        # Recreate surface if size changed
        new_size = (self.pixel_w, self.pixel_h)
        if new_size != self._last_size:
            self._surface = pygame.Surface(new_size, pygame.SRCALPHA)
            self._last_size = new_size
            self._dirty = True

    def set_pct(self, x_pct, y_pct, w_pct, h_pct):
        """Set layout percentages (clamped)."""
        self.x_pct = clamp(x_pct, 0.0, 1.0)
        self.y_pct = clamp(y_pct, 0.0, 1.0)
        self.w_pct = clamp(w_pct, 0.01, 1.0)
        self.h_pct = clamp(h_pct, 0.01, 1.0)
        self._dirty = True

    def set_pixel_rect(self, x, y, w, h, screen_w, screen_h):
        """Set pixel rect and reverse-compute percentages."""
        self.pixel_x = x
        self.pixel_y = y
        self.pixel_w = max(self.min_width, w)
        self.pixel_h = max(self.min_height, h)
        if screen_w > 0:
            self.x_pct = x / screen_w
            self.w_pct = self.pixel_w / screen_w
        if screen_h > 0:
            self.y_pct = y / screen_h
            self.h_pct = self.pixel_h / screen_h
        self._dirty = True

    # ── Rendering ──────────────────────────────────────────────────

    def render(self, ss, fonts, **kwargs):
        """Render content onto self._surface.  Override in subclass."""
        if self._surface is not None:
            self._surface.fill((0, 0, 0, 0))
        self._dirty = False

    def get_surface(self):
        """Return the internal surface."""
        return self._surface

    def mark_dirty(self):
        self._dirty = True

    # ── Input ──────────────────────────────────────────────────────

    def contains_point(self, sx, sy):
        """Test if an absolute screen-space point is inside this box."""
        return (self.pixel_x <= sx < self.pixel_x + self.pixel_w and
                self.pixel_y <= sy < self.pixel_y + self.pixel_h)

    def handle_event(self, event):
        """Handle a pygame event. Return True if consumed."""
        return False

    # ── Serialisation ──────────────────────────────────────────────

    def to_dict(self):
        """Serialise layout to dict (for JSON persistence)."""
        return {
            "x_pct": round(self.x_pct, 4),
            "y_pct": round(self.y_pct, 4),
            "w_pct": round(self.w_pct, 4),
            "h_pct": round(self.h_pct, 4),
            "z_index": self.z_index,
            "is_pinned": self.is_pinned,
            "is_visible": self.is_visible,
        }

    def from_dict(self, d):
        """Restore layout from dict. Validates and clamps all values."""
        if not isinstance(d, dict):
            return
        self.x_pct = clamp(d.get("x_pct", d.get("pin_x_pct", self.x_pct)), 0.0, 1.0)
        self.y_pct = clamp(d.get("y_pct", d.get("pin_y_pct", self.y_pct)), 0.0, 1.0)
        self.w_pct = clamp(d.get("w_pct", d.get("pin_w_pct", self.w_pct)), 0.01, 1.0)
        self.h_pct = clamp(d.get("h_pct", d.get("pin_h_pct", self.h_pct)), 0.01, 1.0)
        self.z_index = int(d.get("z_index", self.z_index))
        self.is_pinned = bool(d.get("is_pinned", self.is_pinned))
        self.is_visible = bool(d.get("is_visible", self.is_visible))
        self._dirty = True

    # ── Layout mode drawing ────────────────────────────────────────

    def draw_layout_overlay(self, screen):
        """Draw drag handles and resize indicators (layout edit mode only)."""
        x, y, w, h = self.pixel_x, self.pixel_y, self.pixel_w, self.pixel_h

        # Translucent highlight
        hl = pygame.Surface((w, h), pygame.SRCALPHA)
        hl.fill((0, 204, 255, 25))
        screen.blit(hl, (x, y))

        # Border
        col = (0, 255, 100) if self.is_pinned else (0, 204, 255)
        pygame.draw.rect(screen, col, (x, y, w, h), 2)

        # Label
        try:
            f = pygame.font.SysFont("consolas", 11)
            lbl = f.render(f"{self.box_id}  z={self.z_index}", True, col)
            screen.blit(lbl, (x + 4, y + 4))

            pin_txt = "\U0001F4CC" if self.is_pinned else ""
            if pin_txt:
                pin_r = f.render(pin_txt, True, col)
                screen.blit(pin_r, (x + w - pin_r.get_width() - 4, y + 4))
        except Exception:
            pass

        # Resize handle (bottom-right corner triangle)
        handle_sz = 12
        hx = x + w - handle_sz
        hy = y + h - handle_sz
        pygame.draw.polygon(screen, col, [(hx + handle_sz, hy),
                                          (hx + handle_sz, hy + handle_sz),
                                          (hx, hy + handle_sz)])

    def __repr__(self):
        return f"<UIBox '{self.box_id}' z={self.z_index} ({self.x_pct:.2f},{self.y_pct:.2f},{self.w_pct:.2f},{self.h_pct:.2f})>"
