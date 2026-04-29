"""
Coordinate transformation pipeline: World → Map → Panel → Screen.

Centralises ALL coordinate conversions so that renderers never do
raw arithmetic on pixel positions.
"""

from utils import clamp


class CoordinateTransformer:
    """Manages the World → Map → Panel → Screen transform chain.

    Terminology:
        world  : simulation world coordinates (= raw satellite image pixels)
        map    : scaled map coordinates (after letterbox into the map panel)
        panel  : coordinates relative to a UIBox panel surface (0,0 = top-left)
        screen : absolute screen coordinates (after panel blit)
    """

    def __init__(self, map_w, map_h, panel_w, panel_h,
                 panel_x=0, panel_y=0, screen_w=1280, screen_h=720):
        self.map_w = max(map_w, 1)
        self.map_h = max(map_h, 1)
        self.panel_w = max(panel_w, 1)
        self.panel_h = max(panel_h, 1)
        self.panel_x = panel_x
        self.panel_y = panel_y
        self.screen_w = screen_w
        self.screen_h = screen_h

        # Compute letterbox fit of map inside panel
        map_aspect = self.map_w / self.map_h
        panel_aspect = self.panel_w / self.panel_h

        if panel_aspect >= map_aspect:
            # Panel wider → pillarbox
            self._dst_h = self.panel_h
            self._dst_w = int(self._dst_h * map_aspect)
        else:
            # Panel taller → letterbox
            self._dst_w = self.panel_w
            self._dst_h = int(self._dst_w / map_aspect)

        self._off_x = (self.panel_w - self._dst_w) // 2
        self._off_y = (self.panel_h - self._dst_h) // 2

    @property
    def scale(self):
        """World → map scale factor (uniform)."""
        return min(self._dst_w / self.map_w, self._dst_h / self.map_h)

    @property
    def dst_size(self):
        """(w, h) of the scaled map image inside the panel."""
        return (self._dst_w, self._dst_h)

    @property
    def offset_in_panel(self):
        """(x, y) offset of scaled map image inside the panel."""
        return (self._off_x, self._off_y)

    # ── Individual transforms ──────────────────────────────────────

    def world_to_map(self, wx, wy):
        """World coords → scaled map coords (within the panel)."""
        mx = self._off_x + wx * self.scale
        my = self._off_y + wy * self.scale
        return (mx, my)

    def map_to_panel(self, mx, my):
        """Map coords → panel coords (identity, since map is inside panel)."""
        return (mx, my)

    def panel_to_screen(self, px, py):
        """Panel coords → screen coords."""
        return (px + self.panel_x, py + self.panel_y)

    # ── Convenience ────────────────────────────────────────────────

    def world_to_screen(self, wx, wy):
        """World coords → final screen coords (convenience chain)."""
        mx, my = self.world_to_map(wx, wy)
        return self.panel_to_screen(mx, my)

    def world_to_panel(self, wx, wy):
        """World coords → panel-local coords."""
        return self.world_to_map(wx, wy)

    def scale_value(self, val):
        """Scale a world-space distance to map-space."""
        return max(1, int(val * self.scale))

    def screen_to_world(self, sx, sy):
        """Screen coords → approximate world coords (for input mapping)."""
        px = sx - self.panel_x
        py = sy - self.panel_y
        mx = px - self._off_x
        my = py - self._off_y
        if self.scale > 0:
            return (mx / self.scale, my / self.scale)
        return (0, 0)

    def is_visible(self, wx, wy, margin=50):
        """True if a world point would be visible in the panel."""
        mx, my = self.world_to_map(wx, wy)
        return (-margin <= mx <= self.panel_w + margin and
                -margin <= my <= self.panel_h + margin)
