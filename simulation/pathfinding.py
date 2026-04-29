"""
Pathfinding — A*, KNN graph, and D* Lite-inspired adaptive planner.

NO PYGAME IMPORTS.
"""

import heapq
from collections import defaultdict

from utils import euclidean_dist
from constants import K_NEIGHBORS


# ═══════════════════════════════════════════════════════════════════
# KNN GRAPH
# ═══════════════════════════════════════════════════════════════════

def build_knn_graph(nodes, k=K_NEIGHBORS, blocked=None):
    """Build a k-nearest-neighbor bidirectional graph.

    Args:
        nodes: dict {node_id: (x, y)}
        k: number of nearest neighbors
        blocked: set of node_ids to exclude

    Returns:
        graph: dict {node_id: [(neighbor_id, weight), ...]}
    """
    blocked = blocked or set()
    active = {nid: pos for nid, pos in nodes.items() if nid not in blocked}
    ids = list(active.keys())
    graph = defaultdict(list)

    for nid in ids:
        dists = []
        for oid in ids:
            if oid != nid:
                d = euclidean_dist(active[nid], active[oid])
                dists.append((d, oid))
        dists.sort()
        for d, oid in dists[:k]:
            if (oid, d) not in graph[nid]:
                graph[nid].append((oid, d))
            if (nid, d) not in graph[oid]:
                graph[oid].append((nid, d))
    return graph


# ═══════════════════════════════════════════════════════════════════
# A* PATHFINDING
# ═══════════════════════════════════════════════════════════════════

def a_star(graph, start, goal, nodes):
    """A* shortest-path from start to goal.

    Returns:
        List of node_ids from start to goal, or None if no path.
    """
    if start == goal:
        return [start]

    open_set = [(0.0, start)]
    came_from = {}
    g = defaultdict(lambda: float("inf"))
    g[start] = 0.0
    closed = set()

    while open_set:
        _, cur = heapq.heappop(open_set)
        if cur == goal:
            path = []
            while cur in came_from:
                path.append(cur)
                cur = came_from[cur]
            path.append(start)
            return path[::-1]

        if cur in closed:
            continue
        closed.add(cur)

        for nb, w in graph.get(cur, []):
            if nb in closed:
                continue
            tentative = g[cur] + w
            if tentative < g[nb]:
                came_from[nb] = cur
                g[nb] = tentative
                h = euclidean_dist(nodes[nb], nodes[goal])
                heapq.heappush(open_set, (tentative + h, nb))

    return None


# ═══════════════════════════════════════════════════════════════════
# ADAPTIVE PATH PLANNER (D* LITE INSPIRED)
# ═══════════════════════════════════════════════════════════════════

class AdaptivePathPlanner:
    """D* Lite-inspired adaptive path planner.

    Maintains node cost values and a priority structure for efficient
    dynamic replanning when nodes become blocked. Initial path is
    computed with A*; subsequent replans update the graph locally
    and recompute only the affected subgraph.

    Falls back to full A* recomputation if incremental approach fails,
    ensuring stability.
    """

    def __init__(self, nodes, k=K_NEIGHBORS):
        self.nodes = dict(nodes)
        self.k = k
        self.blocked = set()
        self.g_values = {}       # node → cost from start
        self.rhs_values = {}     # node → one-step lookahead cost
        self.graph = {}
        self.current_path = []
        self.replan_count = 0
        self.goal = None
        self.start = None
        self._affected_radius = 300  # px — nodes within this of a blocked node are re-evaluated
        self._rebuild_graph()

    def _rebuild_graph(self):
        """Full graph rebuild from scratch."""
        self.graph = build_knn_graph(self.nodes, self.k, self.blocked)
        for nid in self.nodes:
            if nid not in self.blocked:
                self.g_values[nid] = float('inf')
                self.rhs_values[nid] = float('inf')

    def compute_initial_path(self, start, goal):
        """Compute initial path using A*. Returns path list or None."""
        self.start = start
        self.goal = goal
        self._rebuild_graph()
        path = a_star(self.graph, start, goal, self.nodes)
        if path:
            self.current_path = list(path)
            # Record g_values along the path
            cost = 0.0
            self.g_values[start] = 0.0
            self.rhs_values[start] = 0.0
            for i in range(1, len(path)):
                cost += euclidean_dist(self.nodes[path[i - 1]], self.nodes[path[i]])
                self.g_values[path[i]] = cost
                self.rhs_values[path[i]] = cost
        return path

    def update_blocked(self, node_id):
        """Mark a node as blocked and update the graph locally."""
        self.blocked.add(node_id)
        # Remove all edges involving the blocked node
        if node_id in self.graph:
            del self.graph[node_id]
        for nid in list(self.graph.keys()):
            self.graph[nid] = [(nb, w) for nb, w in self.graph[nid] if nb != node_id]
        # Invalidate cost values
        if node_id in self.g_values:
            self.g_values[node_id] = float('inf')
        if node_id in self.rhs_values:
            self.rhs_values[node_id] = float('inf')

    def replan_from(self, current_node, goal=None):
        """Efficient replanning from current_node.

        1. Identify nodes affected by the block (within _affected_radius).
        2. Locally rebuild graph edges for affected nodes only.
        3. Run A* on the patched graph.
        4. If that fails, do a full graph rebuild and retry.

        Returns: new path list, or None if no path exists.
        """
        goal = goal or self.goal
        if goal is None:
            return None

        self.replan_count += 1

        # --- Step 1: Identify affected nodes ---
        affected = set()
        for bid in self.blocked:
            if bid not in self.nodes:
                continue
            for nid in self.nodes:
                if nid not in self.blocked:
                    d = euclidean_dist(self.nodes[nid], self.nodes[bid])
                    if d < self._affected_radius:
                        affected.add(nid)

        # --- Step 2: Locally rebuild edges for affected nodes ---
        if affected:
            active = {nid: pos for nid, pos in self.nodes.items() if nid not in self.blocked}
            active_ids = list(active.keys())
            for nid in affected:
                if nid not in active:
                    continue
                # Recompute neighbors
                dists = []
                for oid in active_ids:
                    if oid != nid:
                        d = euclidean_dist(active[nid], active[oid])
                        dists.append((d, oid))
                dists.sort()
                self.graph[nid] = [(oid, d) for d, oid in dists[:self.k]]
                # Also ensure bidirectionality
                for oid, d in self.graph[nid]:
                    if oid in self.graph:
                        if (nid, d) not in self.graph[oid]:
                            self.graph[oid].append((nid, d))

        # --- Step 3: Run A* on patched graph ---
        path = a_star(self.graph, current_node, goal, self.nodes)

        if path is None:
            # --- Step 4: Full fallback rebuild ---
            self._rebuild_graph()
            path = a_star(self.graph, current_node, goal, self.nodes)

        if path:
            self.current_path = list(path)
            # Update cost values
            cost = 0.0
            self.g_values[current_node] = 0.0
            for i in range(1, len(path)):
                cost += euclidean_dist(self.nodes[path[i - 1]], self.nodes[path[i]])
                self.g_values[path[i]] = cost

        return path
