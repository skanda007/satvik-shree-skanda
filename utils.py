"""
Pure utility functions for GPS-Free Drone Navigation Simulation.

NO PYGAME OR CV2 IMPORTS — usable by any layer.
"""

import math
import subprocess

from constants import GREEN, YELLOW, ORANGE, RED


def euclidean_dist(p1, p2):
    """Euclidean distance between two 2D points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def clamp(value, lo, hi):
    """Clamp a value to [lo, hi]."""
    return max(lo, min(value, hi))


def confidence_color(conf):
    """Map a confidence value [0,1] to a color tuple."""
    if conf >= 0.6:
        return GREEN
    elif conf >= 0.4:
        return YELLOW
    elif conf >= 0.25:
        return ORANGE
    return RED


def pulse(t, speed=3.0, lo=0.3, hi=1.0):
    """Oscillating value for animations."""
    return lo + (hi - lo) * (0.5 + 0.5 * math.sin(t * speed))


def lerp(a, b, t):
    """Linear interpolation from a to b by factor t."""
    return a + (b - a) * clamp(t, 0.0, 1.0)


def try_clipboard_paste():
    """Attempt to get text from system clipboard (Windows)."""
    try:
        r = subprocess.run(
            ["powershell", "-command", "Get-Clipboard"],
            capture_output=True, text=True, timeout=2
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return ""
