"""
Concrete UIBox subclasses — one per dashboard panel.

Each box calls its corresponding render function from panel_renderers.
"""

import pygame

from ui.uibox import UIBox
from rendering.map_renderer import render_map
from rendering.pipeline import CoordinateTransformer
from rendering.panel_renderers import (
    render_pov_panel, render_telemetry_panel, render_performance_panel,
    render_decision_panel, render_confidence_graph, render_process_log,
    render_compass, render_minimap, render_intelligence_overlay,
    render_hud, render_target_lock,
)


class MapBox(UIBox):
    """Main satellite map panel — renders the full navigation view."""

    def __init__(self):
        super().__init__("map", x_pct=0.0, y_pct=0.0, w_pct=0.72, h_pct=0.88,
                         min_width=400, min_height=300, z_index=0)
        self._transformer = None
        self._sat_surface = None           # pygame surface of satellite image
        self._reveal_surface_cache = None  # pre-composed fog reveal
        self._minimap_surf = None

    def set_sat_surface(self, surf):
        self._sat_surface = surf

    def set_reveal_cache(self, surf):
        self._reveal_surface_cache = surf

    def set_minimap_surf(self, surf):
        self._minimap_surf = surf

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0))

        # Build transformer for current panel size
        if ss.img_w > 0 and ss.img_h > 0:
            self._transformer = CoordinateTransformer(
                ss.img_w, ss.img_h,
                self.pixel_w, self.pixel_h,
                self.pixel_x, self.pixel_y,
                kwargs.get('screen_w', 1280), kwargs.get('screen_h', 720)
            )
            render_map(self._surface, ss, self._transformer, fonts,
                       self._sat_surface, self._reveal_surface_cache,
                       self._minimap_surf)

            # Target lock
            render_target_lock(self._surface, ss, self._transformer, fonts)

        self._dirty = False

    @property
    def transformer(self):
        return self._transformer


class MinimapBox(UIBox):
    def __init__(self):
        super().__init__("minimap", x_pct=0.73, y_pct=0.01, w_pct=0.13, h_pct=0.22,
                         min_width=100, min_height=60, z_index=5)
        self._minimap_surf = None

    def set_minimap_surf(self, surf):
        self._minimap_surf = surf

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_minimap(self._surface, ss, fonts, self._minimap_surf)
        self._dirty = False


class POVBox(UIBox):
    def __init__(self):
        super().__init__("pov", x_pct=0.73, y_pct=0.01, w_pct=0.26, h_pct=0.25,
                         min_width=150, min_height=100, z_index=5)

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_pov_panel(self._surface, ss, fonts)
        self._dirty = False


class TelemetryBox(UIBox):
    def __init__(self):
        super().__init__("telemetry", x_pct=0.73, y_pct=0.27, w_pct=0.26, h_pct=0.20,
                         min_width=150, min_height=80, z_index=5)

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_telemetry_panel(self._surface, ss, fonts)
        self._dirty = False


class PerformanceBox(UIBox):
    def __init__(self):
        super().__init__("performance", x_pct=0.01, y_pct=0.70, w_pct=0.20, h_pct=0.18,
                         min_width=180, min_height=90, z_index=5)

    def render(self, ss, fonts, clock=None, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_performance_panel(self._surface, ss, fonts, clock or pygame.time.Clock())
        self._dirty = False


class DecisionBox(UIBox):
    def __init__(self):
        super().__init__("decision", x_pct=0.01, y_pct=0.52, w_pct=0.20, h_pct=0.18,
                         min_width=150, min_height=80, z_index=5)

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_decision_panel(self._surface, ss, fonts)
        self._dirty = False


class ConfidenceBox(UIBox):
    def __init__(self):
        super().__init__("confidence", x_pct=0.01, y_pct=0.35, w_pct=0.13, h_pct=0.12,
                         min_width=100, min_height=50, z_index=5)

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_confidence_graph(self._surface, ss, fonts)
        self._dirty = False


class ProcessLogBox(UIBox):
    def __init__(self):
        super().__init__("process_log", x_pct=0.01, y_pct=0.82, w_pct=0.20, h_pct=0.14,
                         min_width=150, min_height=60, z_index=5)

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_process_log(self._surface, ss, fonts)
        self._dirty = False


class CompassBox(UIBox):
    def __init__(self):
        super().__init__("compass", x_pct=0.22, y_pct=0.01, w_pct=0.28, h_pct=0.04,
                         min_width=200, min_height=25, z_index=5)

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_compass(self._surface, ss, fonts)
        self._dirty = False


class IntelligenceBox(UIBox):
    def __init__(self):
        super().__init__("intelligence", x_pct=0.01, y_pct=0.01, w_pct=0.18, h_pct=0.08,
                         min_width=180, min_height=50, z_index=5)

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_intelligence_overlay(self._surface, ss, fonts)
        self._dirty = False


class HUDBox(UIBox):
    def __init__(self):
        super().__init__("hud", x_pct=0.0, y_pct=0.88, w_pct=1.0, h_pct=0.12,
                         min_width=400, min_height=60, z_index=10)

    def render(self, ss, fonts, **kwargs):
        if self._surface is None:
            return
        self._surface.fill((0, 0, 0, 0))
        render_hud(self._surface, ss, fonts)
        self._dirty = False
