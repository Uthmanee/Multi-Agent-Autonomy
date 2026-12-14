"""
Multi-vehicle routing, closest-car passenger assignment, and V2V safety yielding
for the 2-QCar autonomous driving system.
"""

import heapq
import math
import numpy as np


VALID_WAYPOINT_BOX_HALF_SIZE = 0.1

# Crosswalk rectangles: (min_x, max_x, min_y, max_y)
CROSSWALK_RECTS = [
    (-2.067, -1.52, 0.070, 0.314),
    (1.311, 1.591, 0.564, 1.25),
    (0.64, 0.87, 0.614, 1.3),
    (-0.209, 0.512, 1.455, 1.699),
    (-0.629, -0.358, 0.587, 1.265),
    (-0.25, 0.548, 0.2, 0.434),
]

NODE_COORDS = {
    0: (0.000, -0.167),
    1: (0.265, -0.167),
    2: (1.113, -1.06),
    3: (1.067, -0.826),
    4: (2.204, -0.242),
    5: (1.966, -0.213),
    6: (0.958, 1.085),
    7: (1.274, 0.765),
    8: (-0.99, 1.06),
    9: (-0.902, 0.799),
    10: (-1.319, -0.485),
    11: (0.018, 2.021),
    12: (-0.003, 1.852),
    13: (0.284, 1.92),
    14: (2.225, 3.028),
    15: (1.959, 1.911),
    16: (0.903, 3.573),
    17: (1.495, 3.093),
    18: (0.536, 2.926),
    19: (0.84, 2.868),
    20: (-0.071, 4.414),
    21: (-0.075, 4.179),
    22: (-1.968, 2.653),
    23: (-1.685, 2.418),
}

# V2V proximity yielding parameters (1:10 scale QCar2 is ~0.425m long x ~0.19m wide;
# adjacent opposite lanes are ~0.25-0.28m apart center-to-center).
V2V_MIN_LONG_DIST = 0.05
V2V_STOP_DIST_SAME_DIR = 0.72
V2V_STOP_DIST_CROSSING = 0.65
V2V_STOP_DIST_ONCOMING = 0.58
V2V_LAT_SAME_DIR = 0.20
V2V_LAT_CROSSING = 0.35
V2V_LAT_ONCOMING = 0.16
V2V_DEADLOCK_TIMEOUT_S = 1.5
V2V_PRIORITY_CLEAR_S = 2.5


class CityGraph:
    """Directed graph representation of the SDCS right-hand-traffic road network."""

    def __init__(self):
        self.edges = {
            0: [2],
            1: [7, 8, 13],
            2: [4],
            3: [1],
            4: [6, 14],
            5: [3],
            6: [0, 8, 13],
            7: [5, 14],
            8: [10, 23],
            9: [0, 7, 13],
            10: [1, 2],
            11: [12],
            12: [0, 7, 8],
            13: [19],
            14: [16, 20],
            15: [5, 6],
            16: [17, 18],
            17: [15, 16, 20],
            18: [11],
            19: [17],
            20: [22],
            21: [16],
            22: [9, 10],
            23: [21],
        }

    def _point_segment_distance(self, px, py, x1, y1, x2, y2):
        """Calculate Euclidean distance from a point to a line segment."""
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            return math.hypot(px - x1, py - y1)

        t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
        t = max(0.0, min(1.0, t))

        closest_x = x1 + t * dx
        closest_y = y1 + t * dy
        return math.hypot(px - closest_x, py - closest_y)

    def _is_on_right_side(self, px, py, x1, y1, x2, y2):
        v_x = x2 - x1
        v_y = y2 - y1
        p_x = px - x1
        p_y = py - y1
        cross_product = v_x * p_y - v_y * p_x
        return cross_product <= 0

    def get_closest_edge(self, x, y):
        best_edge = None
        min_score = float("inf")

        closest_node = None
        min_node_dist = float("inf")
        for n_id, n_coords in NODE_COORDS.items():
            d = math.hypot(x - n_coords[0], y - n_coords[1])
            if d < min_node_dist:
                min_node_dist = d
                closest_node = n_id

        for u, neighbors in self.edges.items():
            for v in neighbors:
                p1 = NODE_COORDS.get(u)
                p2 = NODE_COORDS.get(v)
                if not p1 or not p2:
                    continue

                dist = self._point_segment_distance(x, y, p1[0], p1[1], p2[0], p2[1])
                is_right = self._is_on_right_side(x, y, p1[0], p1[1], p2[0], p2[1])

                score = dist
                tolerance = 0.15

                if u == closest_node or v == closest_node:
                    if is_right or dist < tolerance:
                        score -= 100.0

                if not is_right and dist > tolerance:
                    score += 100.0

                if score < min_score:
                    min_score = score
                    best_edge = (u, v)

        if best_edge is None:
            return (10, 1)

        return best_edge

    def find_shortest_path_with_cost(self, start_node, end_node, avoid_nodes=None):
        """Dijkstra shortest path returning (cost_meters, node_list) or (inf, None).

        Nodes in avoid_nodes (other than start_node and end_node) are skipped when
        finding the route. Callers should fall back to avoid_nodes=None if None is returned.
        """
        blocked = set(avoid_nodes) if avoid_nodes else set()
        blocked.discard(start_node)
        blocked.discard(end_node)

        pq = [(0.0, start_node, [])]
        visited = set()
        min_cost = {node: float("inf") for node in self.edges}
        min_cost[start_node] = 0.0

        while pq:
            cost, current, path = heapq.heappop(pq)
            if current in visited:
                continue
            visited.add(current)

            path = path + [current]
            if current == end_node:
                return float(cost), path

            for neighbor in self.edges.get(current, []):
                if neighbor in blocked:
                    continue
                p1 = NODE_COORDS.get(current)
                p2 = NODE_COORDS.get(neighbor)
                weight = (
                    math.hypot(p1[0] - p2[0], p1[1] - p2[1]) if p1 and p2 else 1.0
                )
                new_cost = cost + weight
                if new_cost < min_cost.get(neighbor, float("inf")):
                    min_cost[neighbor] = new_cost
                    heapq.heappush(pq, (new_cost, neighbor, path))

        return float("inf"), None

    def find_shortest_path(self, start_node, end_node, avoid_nodes=None):
        """Standard Dijkstra returning a list of node IDs or None."""
        _, path = self.find_shortest_path_with_cost(
            start_node, end_node, avoid_nodes=avoid_nodes
        )
        return path


def is_point_in_crosswalk(point):
    x, y = float(point[0]), float(point[1])
    for min_x, max_x, min_y, max_y in CROSSWALK_RECTS:
        if min_x <= x <= max_x and min_y <= y <= max_y:
            return True
    return False


def is_point_in_waypoint_box(point, waypoints, half_size=VALID_WAYPOINT_BOX_HALF_SIZE):
    """Check if point is within an axis-aligned square (half_size) of any waypoint."""
    if waypoints is None or waypoints.size == 0:
        return True, 0.0

    dx = np.abs(waypoints[:, 0] - point[0])
    dy = np.abs(waypoints[:, 1] - point[1])
    linf_dist = np.maximum(dx, dy)
    min_linf = float(np.min(linf_dist))
    return min_linf <= half_size, min_linf


def deduplicate_consecutive_nodes(node_sequence):
    if not node_sequence:
        return []
    cleaned = [int(node_sequence[0])]
    for node_id in node_sequence[1:]:
        node_int = int(node_id)
        if node_int != cleaned[-1]:
            cleaned.append(node_int)
    return cleaned


def prepend_edge_prefix(path, prefix):
    if not path or not prefix:
        return deduplicate_consecutive_nodes(path)

    merged = list(prefix)
    if merged[-1] == path[0]:
        merged.extend(path[1:])
    else:
        merged.extend(path)
    return deduplicate_consecutive_nodes(merged)


def find_edge_for_coordinate(target_coords, roadmap, heading_rad=None):
    """Snap a 2D coordinate to the closest roadmap edge using waypoint proximity.

    When heading_rad is given (for snapping a live vehicle pose), edges whose
    local tangent opposes the vehicle heading are penalized so vehicles near
    intersections or adjacent opposite lanes snap onto their true lane.
    """
    if roadmap is None:
        return None, None, None, None, None

    best_edge = None
    best_score = float("inf")
    best_dist = float("inf")
    best_idx = None
    best_count = None
    target = np.array(target_coords[:2], dtype=float)
    heading_vec = (
        np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=float)
        if heading_rad is not None
        else None
    )

    for edge in roadmap.edges:
        if edge.waypoints is None or edge.waypoints.size == 0:
            continue

        wp = edge.waypoints[:2, :].T
        deltas = wp - target
        dists = np.hypot(deltas[:, 0], deltas[:, 1])
        min_idx = int(np.argmin(dists))
        min_dist = float(dists[min_idx])

        score = min_dist
        if heading_vec is not None:
            if wp.shape[0] >= 2:
                i0 = max(0, min_idx - 1)
                i1 = min(wp.shape[0] - 1, min_idx + 1)
                seg = wp[i1] - wp[i0]
            else:
                seg = edge.toNode.pose[:2, 0] - edge.fromNode.pose[:2, 0]
            seg_norm = float(np.linalg.norm(seg))
            if seg_norm > 1e-6:
                alignment = float(np.dot(seg / seg_norm, heading_vec))
                # Penalize opposing/crossing edges smoothly when snapping vehicle pose
                score += (1.0 - alignment) * 0.25

        if score < best_score:
            best_score = score
            best_dist = min_dist
            best_edge = edge
            best_idx = min_idx
            best_count = int(wp.shape[0])

    if best_edge is None:
        return None, None, None, None, None

    u = roadmap.nodes.index(best_edge.fromNode)
    v = roadmap.nodes.index(best_edge.toNode)
    return u, v, best_dist, best_idx, best_count


def find_candidate_edges_for_coordinate(target_coords, roadmap, near_tol=0.035):
    """Return all roadmap edges near the closest waypoint distance to target_coords.

    When target_coords lies right at a shared junction node (e.g. Node 2 where
    (0, 2), (10, 2), and (2, 4) all meet), returning every incident edge within
    (min_dist + near_tol) lets the router avoid an unnecessary loop just to enter
    the node from an arbitrary incoming edge. For mid-road coordinates only a
    single edge is returned because adjacent opposite lanes are ~0.25-0.28m apart.
    """
    if roadmap is None:
        return []

    target = np.array(target_coords[:2], dtype=float)
    scored = []
    min_overall = float("inf")

    for edge in roadmap.edges:
        if edge.waypoints is None or edge.waypoints.size == 0:
            continue

        wp = edge.waypoints[:2, :].T
        deltas = wp - target
        dists = np.hypot(deltas[:, 0], deltas[:, 1])
        min_idx = int(np.argmin(dists))
        min_dist = float(dists[min_idx])
        u = roadmap.nodes.index(edge.fromNode)
        v = roadmap.nodes.index(edge.toNode)
        scored.append((min_dist, u, v, min_idx, int(wp.shape[0])))
        if min_dist < min_overall:
            min_overall = min_dist

    if not scored:
        return []

    threshold = min_overall + float(near_tol)
    candidates = [item for item in scored if item[0] <= threshold]
    candidates.sort(key=lambda item: item[0])
    return [(u, v, dist, idx, cnt) for (dist, u, v, idx, cnt) in candidates]


def get_optimal_path(
    start_node,
    target_coords,
    graph,
    roadmap=None,
    current_edge=None,
    current_edge_idx=None,
):
    """Compute optimal directed node path from start_node to target_coords.

    Handles both standard multi-edge paths, coordinates landing right on a
    multi-edge node (picking the shortest reachable incident edge), and
    same-edge forward targets without unnecessary full-map loops.

    Returns:
        tuple: (path, next_start_node, edge_prefix, target_edge_idx)
    """
    candidates = find_candidate_edges_for_coordinate(target_coords, roadmap)
    if not candidates:
        u, v = graph.get_closest_edge(target_coords[0], target_coords[1])
        candidates = [(u, v, 0.0, None, None)]

    best_result = None
    best_cost = float("inf")

    for u, v, snap_dist, target_idx, _ in candidates:
        # Target lies ahead on the exact edge the vehicle is currently sitting on.
        if (
            current_edge is not None
            and tuple(current_edge) == (u, v)
            and current_edge_idx is not None
            and target_idx is not None
            and target_idx >= current_edge_idx
        ):
            return [u, v], v, [u, v], target_idx

        base_cost, base_path = graph.find_shortest_path_with_cost(start_node, u)
        if not base_path:
            continue

        path = list(base_path) + [v]
        if current_edge is not None:
            path = prepend_edge_prefix(path, list(current_edge))
        else:
            path = deduplicate_consecutive_nodes(path)

        # Include approximate progress along final edge (u, v) so incoming edge (..., N)
        # and outgoing edge (N, ...) right at node N compare on true driving length.
        pu = NODE_COORDS.get(u)
        if pu is not None:
            tail_cost = math.hypot(target_coords[0] - pu[0], target_coords[1] - pu[1])
        else:
            tail_cost = 0.0
        total_cost = base_cost + tail_cost + snap_dist * 0.5

        if total_cost < best_cost:
            best_cost = total_cost
            best_result = (path, v, [u, v], target_idx)

    if best_result is None:
        return None, None, None, None

    return best_result


def build_truncated_waypoints(roadmap, node_sequence, target_coords, current_pos=None):
    """Generate waypoints for node_sequence and truncate cleanly at target_coords.

    Anchors the start search to the first edge and the target truncation to the
    final edge so looping routes (e.g. [u, v, ..., u, v]) never prematurely snap
    to the wrong pass of a repeated edge.

    Returns:
        tuple: (truncated_waypoints_2xN, start_idx, closest_idx, target_snap_dist, total_wps)
    """
    cleaned = deduplicate_consecutive_nodes(node_sequence)
    if roadmap is None or len(cleaned) < 2:
        fallback = (
            np.array([[current_pos[0]], [current_pos[1]]], dtype=float)
            if current_pos is not None
            else np.array([[target_coords[0]], [target_coords[1]]], dtype=float)
        )
        snap = float(np.linalg.norm(fallback[:, 0] - np.array(target_coords[:2], dtype=float)))
        return fallback, 0, 0, snap, 1

    path_waypoints = roadmap.generate_path(cleaned)
    if path_waypoints is None or path_waypoints.size == 0:
        return None, 0, 0, float("inf"), 0

    # Include the terminal node pose (RoadMap.generate_path trims the last column)
    end_pose = roadmap.nodes[cleaned[-1]].pose[:2, :]
    if path_waypoints.shape[1] == 0 or np.linalg.norm(path_waypoints[:2, -1] - end_pose[:, 0]) > 1e-6:
        path_waypoints = np.hstack((path_waypoints, end_pose))

    total_wps = int(path_waypoints.shape[1])
    path_points_2d = path_waypoints[:2, :].T
    target_xy = np.array(target_coords[:2], dtype=float)

    # Locate target waypoint on the final edge first (avoids snapping onto an
    # earlier occurrence of the same edge on a looped route).
    tail_start = 0
    if len(cleaned) >= 2:
        last_seg = roadmap.find_shortest_path(cleaned[-2], cleaned[-1])
        if last_seg is not None and last_seg.shape[1] > 0:
            tail_start = max(0, total_wps - int(last_seg.shape[1]))

    tail_dists = np.linalg.norm(path_points_2d[tail_start:] - target_xy, axis=1)
    tail_rel = int(np.argmin(tail_dists))
    tail_min_dist = float(tail_dists[tail_rel])

    global_dists = np.linalg.norm(path_points_2d - target_xy, axis=1)
    global_idx = int(np.argmin(global_dists))
    global_min_dist = float(global_dists[global_idx])

    if tail_min_dist <= max(0.35, global_min_dist + 0.05):
        closest_idx = tail_start + tail_rel
        snap_dist = tail_min_dist
    else:
        closest_idx = global_idx
        snap_dist = global_min_dist

    truncated = path_waypoints[:, : closest_idx + 1]

    start_idx = 0
    if current_pos is not None and truncated.shape[1] > 0:
        curr_xy = np.array(current_pos[:2], dtype=float)
        head_end = truncated.shape[1]
        if len(cleaned) >= 2:
            first_seg = roadmap.find_shortest_path(cleaned[0], cleaned[1])
            if first_seg is not None and first_seg.shape[1] > 0:
                head_end = min(truncated.shape[1], int(first_seg.shape[1]))

        head_dists = np.linalg.norm(truncated[:2, :head_end].T - curr_xy, axis=1)
        head_idx = int(np.argmin(head_dists))
        head_min_dist = float(head_dists[head_idx])

        all_dists = np.linalg.norm(truncated[:2, :].T - curr_xy, axis=1)
        all_idx = int(np.argmin(all_dists))
        all_min_dist = float(all_dists[all_idx])

        if head_min_dist <= max(0.45, all_min_dist + 0.05):
            start_idx = head_idx
        else:
            start_idx = all_idx

    return truncated, start_idx, closest_idx, snap_dist, total_wps


def compute_waypoint_arc_length(waypoints_2xN, start_idx=0):
    """Compute polyline arc length along a 2xN waypoint array from start_idx."""
    if waypoints_2xN is None or waypoints_2xN.shape[1] <= start_idx + 1:
        return 0.0
    diffs = np.diff(waypoints_2xN[:2, start_idx:], axis=1)
    return float(np.sum(np.linalg.norm(diffs, axis=0)))


def estimate_graph_path_length(node_sequence, current_pos=None, target_coords=None):
    """Fallback route distance using NODE_COORDS when curved waypoints aren't available."""
    if not node_sequence:
        return float("inf")
    cleaned = deduplicate_consecutive_nodes(node_sequence)
    total = 0.0
    for u, v in zip(cleaned[:-1], cleaned[1:]):
        p1 = NODE_COORDS.get(u)
        p2 = NODE_COORDS.get(v)
        if p1 and p2:
            total += math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if len(cleaned) >= 2 and current_pos is not None:
        # Subtract progress already made past the first node toward the second node
        p0 = np.array(NODE_COORDS[cleaned[0]], dtype=float)
        p1 = np.array(NODE_COORDS[cleaned[1]], dtype=float)
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len > 1e-6:
            proj = float(np.dot(np.array(current_pos[:2]) - p0, seg / seg_len))
            total -= max(0.0, min(seg_len, proj))
    if len(cleaned) >= 2 and target_coords is not None:
        # Subtract remaining tail on final edge past target_coords
        pu = np.array(NODE_COORDS[cleaned[-2]], dtype=float)
        pv = np.array(NODE_COORDS[cleaned[-1]], dtype=float)
        seg = pv - pu
        seg_len = float(np.linalg.norm(seg))
        if seg_len > 1e-6:
            proj = float(np.dot(np.array(target_coords[:2]) - pu, seg / seg_len))
            total -= max(0.0, min(seg_len, seg_len - max(0.0, proj)))
    return max(0.0, float(total))


def evaluate_vehicle_to_pickup(vehicle_state, pickup_coords, graph, roadmap=None):
    """Compute navigable route path, route distance, and Euclidean distance to a pickup.

    vehicle_state dict keys:
        - id: vehicle identifier (e.g. 0 or 1)
        - name: display label (e.g. "Car 0")
        - pos: (x, y) current position
        - start_node: node ID to plan forward from
        - current_edge: optional (u, v) tuple if currently parked mid-edge
        - current_edge_idx: optional waypoint index along current_edge
    """
    pos = np.array(vehicle_state["pos"][:2], dtype=float)
    target = np.array(pickup_coords[:2], dtype=float)
    euclidean_dist = float(np.linalg.norm(target - pos))

    path, next_node, edge_prefix, target_edge_idx = get_optimal_path(
        start_node=vehicle_state["start_node"],
        target_coords=pickup_coords,
        graph=graph,
        roadmap=roadmap,
        current_edge=vehicle_state.get("current_edge"),
        current_edge_idx=vehicle_state.get("current_edge_idx"),
    )

    if not path:
        return {
            "path": None,
            "next_node": None,
            "edge_prefix": None,
            "target_edge_idx": None,
            "route_dist": float("inf"),
            "euclidean_dist": euclidean_dist,
        }

    if roadmap is not None:
        truncated, start_idx, _, snap_dist, _ = build_truncated_waypoints(
            roadmap, path, pickup_coords, current_pos=pos
        )
        if truncated is not None:
            route_dist = compute_waypoint_arc_length(truncated, start_idx=start_idx) + snap_dist
        else:
            route_dist = float("inf")
    else:
        route_dist = estimate_graph_path_length(path, current_pos=pos, target_coords=target)

    return {
        "path": path,
        "next_node": next_node,
        "edge_prefix": edge_prefix,
        "target_edge_idx": target_edge_idx,
        "route_dist": float(route_dist),
        "euclidean_dist": euclidean_dist,
    }


def assign_passengers_to_vehicles(
    vehicle_states,
    passengers,
    graph,
    roadmap=None,
    metric="route",
):
    """Assign 2 passengers (1-to-1) to 2 vehicles minimizing pickup distance.

    Args:
        vehicle_states: list of 2 dicts describing Car 0 and Car 1 live positions/anchors.
        passengers: list of 2 dicts, each with keys {"id", "pickup", "dropoff"}.
        graph: CityGraph instance.
        roadmap: optional CustomRoadMap instance for exact curved arc-length distance.
        metric: "route" (navigable directed path distance, default) or "euclidean".

    Returns:
        dict with keys:
            - assignments: list of (vehicle_index, passenger_index, eval_dict)
            - cost_matrix: 2x2 dict keyed by (v_idx, p_idx) -> eval_dict
            - metric: metric used ("route" or "euclidean")
            - option_a_cost: total cost for (V0->P0, V1->P1)
            - option_b_cost: total cost for (V0->P1, V1->P0)
            - selected_option: "A" or "B"
    """
    if len(vehicle_states) != 2 or len(passengers) != 2:
        raise ValueError("assign_passengers_to_vehicles expects exactly 2 vehicles and 2 passengers.")

    metric_key = "route_dist" if metric == "route" else "euclidean_dist"

    cost_matrix = {}
    for v_idx, v_state in enumerate(vehicle_states):
        for p_idx, pax in enumerate(passengers):
            cost_matrix[(v_idx, p_idx)] = evaluate_vehicle_to_pickup(
                v_state, pax["pickup"], graph, roadmap=roadmap
            )

    c00 = cost_matrix[(0, 0)][metric_key]
    c11 = cost_matrix[(1, 1)][metric_key]
    c01 = cost_matrix[(0, 1)][metric_key]
    c10 = cost_matrix[(1, 0)][metric_key]

    opt_a_total = c00 + c11
    opt_b_total = c01 + c10

    # Ensure unreachable assignments are never preferred when an alternative exists
    a_valid = cost_matrix[(0, 0)]["path"] is not None and cost_matrix[(1, 1)]["path"] is not None
    b_valid = cost_matrix[(0, 1)]["path"] is not None and cost_matrix[(1, 0)]["path"] is not None

    if not a_valid and not b_valid:
        return None

    if a_valid and not b_valid:
        choose_a = True
    elif b_valid and not a_valid:
        choose_a = False
    elif abs(opt_a_total - opt_b_total) > 1e-6:
        choose_a = opt_a_total < opt_b_total
    else:
        # Tie-breaker 1: minimize worst-case (maximum) individual pickup distance
        max_a = max(c00, c11)
        max_b = max(c01, c10)
        if abs(max_a - max_b) > 1e-6:
            choose_a = max_a < max_b
        else:
            # Tie-breaker 2: straight-line Euclidean total, then default to Option A
            euc_a = cost_matrix[(0, 0)]["euclidean_dist"] + cost_matrix[(1, 1)]["euclidean_dist"]
            euc_b = cost_matrix[(0, 1)]["euclidean_dist"] + cost_matrix[(1, 0)]["euclidean_dist"]
            choose_a = euc_a <= euc_b

    if choose_a:
        assignments = [
            (0, 0, cost_matrix[(0, 0)]),
            (1, 1, cost_matrix[(1, 1)]),
        ]
        selected = "A"
    else:
        assignments = [
            (0, 1, cost_matrix[(0, 1)]),
            (1, 0, cost_matrix[(1, 0)]),
        ]
        selected = "B"

    return {
        "assignments": assignments,
        "cost_matrix": cost_matrix,
        "metric": metric,
        "option_a_cost": float(opt_a_total),
        "option_b_cost": float(opt_b_total),
        "selected_option": selected,
    }


def _find_roadmap_edge(roadmap, u, v):
    """Return the RoadMapEdge matching node indices (u, v) if it has waypoints."""
    if roadmap is None:
        return None
    if not (0 <= u < len(roadmap.nodes) and 0 <= v < len(roadmap.nodes)):
        return None
    from_node = roadmap.nodes[u]
    to_node = roadmap.nodes[v]
    for edge in roadmap.edges:
        if (
            edge.fromNode is from_node
            and edge.toNode is to_node
            and edge.waypoints is not None
            and edge.waypoints.size > 0
        ):
            return edge
    return None


def _get_edge_unit_tangent(edge, idx=None, ref_coords=None):
    """Return the unit forward tangent vector of edge near idx (or ref_coords)."""
    wp = edge.waypoints[:2, :].T
    n_pts = int(wp.shape[0])
    if idx is None and ref_coords is not None and n_pts > 0:
        target = np.array(ref_coords[:2], dtype=float)
        idx = int(np.argmin(np.hypot(wp[:, 0] - target[0], wp[:, 1] - target[1])))

    if n_pts >= 2 and idx is not None:
        clamped = max(0, min(int(idx), n_pts - 1))
        i0 = max(0, clamped - 1)
        i1 = min(n_pts - 1, clamped + 1)
        seg = wp[i1] - wp[i0]
    else:
        seg = edge.toNode.pose[:2, 0] - edge.fromNode.pose[:2, 0]

    seg_norm = float(np.linalg.norm(seg))
    if seg_norm <= 1e-9:
        return None
    return seg / seg_norm


def find_overlapping_departure_edges(
    stop_coords,
    arrival_edge,
    arrival_edge_idx,
    roadmap,
    near_tol=0.035,
    min_heading_cos=0.90,
):
    """Return all co-directional overlapping edges a vehicle may depart along from stop_coords.

    When a pickup or drop-off sits on a shared straight approach before an
    intersection split (e.g. D1 = (-0.905, 0.800) where (9, 0), (9, 7), and
    (9, 13) overlap) or right on a multi-exit junction node (u == arr_v), every
    candidate edge within near_tol whose local forward tangent aligns within
    arccos(min_heading_cos) (~26 deg) is returned. Perpendicular crossing edges
    and opposite-direction lanes are strictly excluded.

    Returns:
        list of (u, v, edge_idx) tuples, always including arrival_edge first.
    """
    if arrival_edge is None:
        return []

    arr_u, arr_v = int(arrival_edge[0]), int(arrival_edge[1])
    departures = [(arr_u, arr_v, arrival_edge_idx)]
    if roadmap is None:
        return departures

    arr_edge_obj = _find_roadmap_edge(roadmap, arr_u, arr_v)
    if arr_edge_obj is None:
        return departures

    arr_tangent = _get_edge_unit_tangent(
        arr_edge_obj, idx=arrival_edge_idx, ref_coords=stop_coords
    )
    if arr_tangent is None:
        return departures

    for u, v, _, cand_idx, _ in find_candidate_edges_for_coordinate(
        stop_coords, roadmap, near_tol=near_tol
    ):
        if (u, v) == (arr_u, arr_v):
            continue
        # Allow sibling exits from the same node (shared approach before a fork)
        # or outgoing exits starting right at the terminal junction node arr_v.
        if u not in (arr_u, arr_v):
            continue

        cand_edge_obj = _find_roadmap_edge(roadmap, u, v)
        if cand_edge_obj is None:
            continue

        cand_tangent = _get_edge_unit_tangent(
            cand_edge_obj, idx=cand_idx, ref_coords=stop_coords
        )
        if cand_tangent is None:
            continue

        if float(np.dot(arr_tangent, cand_tangent)) >= float(min_heading_cos):
            departures.append((int(u), int(v), cand_idx))

    return departures


def _measure_leg_cost(roadmap, node_sequence, from_coords, to_coords):
    """Measure true driving distance of node_sequence from from_coords to to_coords."""
    if not node_sequence:
        return float("inf")
    if roadmap is not None:
        truncated, start_idx, _, snap_dist, _ = build_truncated_waypoints(
            roadmap, node_sequence, to_coords, current_pos=from_coords
        )
        if truncated is None:
            return float("inf")
        return compute_waypoint_arc_length(truncated, start_idx=start_idx) + snap_dist
    return estimate_graph_path_length(
        node_sequence, current_pos=from_coords, target_coords=to_coords
    )


def _plan_hub_leg_from_edge(
    dep_edge,
    dep_edge_idx,
    dropoff_coords,
    home_hub_target,
    graph,
    roadmap=None,
    home_edge=None,
    avoid_hub_nodes=None,
):
    """Plan return-to-hub leg departing along dep_edge, preferring peer-hub avoidance.

    Returns:
        tuple: (crosses_avoid_hub, path_to_hub, leg_cost) or None if unreachable.
    """
    dep_u, dep_v = int(dep_edge[0]), int(dep_edge[1])
    prefix = [dep_u, dep_v]
    avoid_set = set(avoid_hub_nodes) if avoid_hub_nodes else set()

    def build_candidate(use_avoid):
        active_avoid = avoid_set if use_avoid else None
        if home_edge is not None:
            hub_u, hub_v = int(home_edge[0]), int(home_edge[1])
            _, _, _, hub_idx, _ = find_edge_for_coordinate(home_hub_target, roadmap)
            if (
                (dep_u, dep_v) == (hub_u, hub_v)
                and dep_edge_idx is not None
                and hub_idx is not None
                and hub_idx >= dep_edge_idx
            ):
                return [hub_u, hub_v]
            base_hub_path = graph.find_shortest_path(
                dep_v, hub_u, avoid_nodes=active_avoid
            )
            if not base_hub_path:
                return None
            base_hub_path = list(base_hub_path) + [hub_v]
            return prepend_edge_prefix(base_hub_path, prefix)

        candidates = find_candidate_edges_for_coordinate(home_hub_target, roadmap)
        if not candidates:
            hu, hv = graph.get_closest_edge(home_hub_target[0], home_hub_target[1])
            candidates = [(hu, hv, 0.0, None, None)]

        best_path = None
        best_cost = float("inf")
        for hu, hv, _, h_idx, _ in candidates:
            if (
                (dep_u, dep_v) == (hu, hv)
                and dep_edge_idx is not None
                and h_idx is not None
                and h_idx >= dep_edge_idx
            ):
                return [hu, hv]
            base_hub_path = graph.find_shortest_path(
                dep_v, hu, avoid_nodes=active_avoid
            )
            if not base_hub_path:
                continue
            cand_path = prepend_edge_prefix(list(base_hub_path) + [hv], prefix)
            cost = _measure_leg_cost(roadmap, cand_path, dropoff_coords, home_hub_target)
            if cost < best_cost:
                best_cost = cost
                best_path = cand_path
        return best_path

    if avoid_set:
        avoiding_path = build_candidate(use_avoid=True)
        if avoiding_path:
            interior = set(avoiding_path[1:-1])
            cost = _measure_leg_cost(roadmap, avoiding_path, dropoff_coords, home_hub_target)
            return (bool(interior & avoid_set), avoiding_path, cost)

    fallback_path = build_candidate(use_avoid=False)
    if not fallback_path:
        return None
    interior = set(fallback_path[1:-1])
    cost = _measure_leg_cost(roadmap, fallback_path, dropoff_coords, home_hub_target)
    return (bool(interior & avoid_set), fallback_path, cost)


def _align_trailing_sibling_edge(path, new_u, new_v, stop_coords, roadmap, near_tol=0.035):
    """If path ends on a sibling edge (new_u, old_v), rewrite it to (new_u, new_v) safely."""
    out = list(path)
    if len(out) < 2 or out[-2] != new_u or out[-1] == new_v:
        return out
    candidate = out[:-1] + [int(new_v)]
    if roadmap is not None:
        orig_tw, _, _, orig_snap, _ = build_truncated_waypoints(roadmap, out, stop_coords)
        cand_tw, _, _, cand_snap, _ = build_truncated_waypoints(roadmap, candidate, stop_coords)
        if orig_tw is None or cand_tw is None or cand_snap > orig_snap + near_tol:
            return out
    return candidate


def plan_full_vehicle_mission(
    pickup_eval,
    pickup_coords,
    dropoff_coords,
    home_hub_target,
    graph,
    roadmap=None,
    return_to_hub=True,
    home_edge=None,
    avoid_hub_nodes=None,
    lookahead_tie_tol=0.05,
):
    """Build complete multi-leg routes (pickup, dropoff, optional hub return) for one car.

    Uses look-ahead edge selection at both pickup and drop-off: when a stop lies
    on a shared co-directional approach before an intersection split (e.g.
    (-0.905, 0.800) where (9, 0), (9, 7), and (9, 13) overlap) or on a multi-exit
    node, all heading-aligned overlapping edges are evaluated so the car picks
    the optimal outgoing branch instead of being locked to an arbitrary tie-break.

    Stage 1 minimizes passenger driving distance (Pickup -> Drop-off) across all
    overlapping pickup departure edges and drop-off candidate edges, keeping
    options within lookahead_tie_tol meters of the shortest passenger leg.
    Stage 2 selects the drop-off departure edge that minimizes return-to-hub
    distance while preferring routes that bypass avoid_hub_nodes.
    """
    orig_pickup_path = pickup_eval["path"]
    if not orig_pickup_path:
        return None

    orig_pickup_prefix = pickup_eval["edge_prefix"]
    orig_pickup_idx = pickup_eval["target_edge_idx"]
    orig_pickup_next = pickup_eval["next_node"]

    # 1. Gather valid co-directional departure edges from pickup
    if orig_pickup_prefix is not None:
        pickup_departures = find_overlapping_departure_edges(
            pickup_coords, orig_pickup_prefix, orig_pickup_idx, roadmap
        )
    else:
        pickup_departures = [(None, orig_pickup_next, None)]

    # 2. Gather candidate target edges at drop-off
    dropoff_candidates = find_candidate_edges_for_coordinate(dropoff_coords, roadmap)
    if not dropoff_candidates:
        du, dv = graph.get_closest_edge(dropoff_coords[0], dropoff_coords[1])
        dropoff_candidates = [(du, dv, 0.0, None, None)]

    # Stage 1: Evaluate all (pickup_departure -> dropoff_candidate) passenger legs
    p2d_options = []
    min_p2d_cost = float("inf")
    for pu, pv, p_idx in pickup_departures:
        for du, dv, d_snap, d_idx, _ in dropoff_candidates:
            if (
                pu is not None
                and (pu, pv) == (du, dv)
                and p_idx is not None
                and d_idx is not None
                and d_idx >= p_idx
            ):
                p2d_path = [int(du), int(dv)]
            else:
                base_path = graph.find_shortest_path(pv, du)
                if not base_path:
                    continue
                raw_path = list(base_path) + [int(dv)]
                if pu is not None:
                    p2d_path = prepend_edge_prefix(raw_path, [int(pu), int(pv)])
                else:
                    p2d_path = deduplicate_consecutive_nodes(raw_path)

            p2d_cost = _measure_leg_cost(roadmap, p2d_path, pickup_coords, dropoff_coords)
            if not math.isfinite(p2d_cost):
                continue

            if p2d_cost < min_p2d_cost:
                min_p2d_cost = p2d_cost
            p2d_options.append(
                {
                    "pu": pu,
                    "pv": pv,
                    "du": int(du),
                    "dv": int(dv),
                    "d_snap": float(d_snap),
                    "d_idx": d_idx,
                    "p2d_path": p2d_path,
                    "p2d_cost": float(p2d_cost),
                }
            )

    if not p2d_options:
        return None

    # Keep only passenger legs essentially tied with the shortest Pickup -> Drop-off
    # so a passenger is never detoured merely to shorten the empty return-to-hub leg.
    shortlisted = [
        opt for opt in p2d_options if opt["p2d_cost"] <= min_p2d_cost + float(lookahead_tie_tol)
    ]

    # Stage 2: Choose the drop-off departure edge that gives the best hub return
    chosen = None
    if return_to_hub and home_hub_target is not None:
        best_rank = None
        for opt in shortlisted:
            du, dv, d_idx = opt["du"], opt["dv"], opt["d_idx"]
            dropoff_departures = find_overlapping_departure_edges(
                dropoff_coords, (du, dv), d_idx, roadmap
            )
            for hu, hv, h_idx in dropoff_departures:
                # If switching to an outgoing edge starting at terminal node dv,
                # start prefix cleanly at [hu, hv] (same physical point dv).
                hub_res = _plan_hub_leg_from_edge(
                    dep_edge=(hu, hv),
                    dep_edge_idx=h_idx,
                    dropoff_coords=dropoff_coords,
                    home_hub_target=home_hub_target,
                    graph=graph,
                    roadmap=roadmap,
                    home_edge=home_edge,
                    avoid_hub_nodes=avoid_hub_nodes,
                )
                if hub_res is None:
                    continue
                crosses_avoid, hub_path, hub_cost = hub_res
                rank = (crosses_avoid, hub_cost, opt["p2d_cost"], opt["d_snap"])
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    chosen = (opt, (hu, hv), h_idx, hub_path)

        if chosen is None:
            return None
    else:
        best_opt = min(shortlisted, key=lambda o: (o["p2d_cost"], o["d_snap"]))
        chosen = (best_opt, (best_opt["du"], best_opt["dv"]), best_opt["d_idx"], None)

    best_opt, (final_du, final_dv), final_d_idx, path_to_hub = chosen

    # Keep arrival path trailing edge consistent when switching between sibling exits
    path_to_pickup = list(orig_pickup_path)
    pickup_prefix = list(orig_pickup_prefix) if orig_pickup_prefix is not None else None
    if best_opt["pu"] is not None:
        if orig_pickup_prefix is not None and best_opt["pu"] == orig_pickup_prefix[0]:
            path_to_pickup = _align_trailing_sibling_edge(
                path_to_pickup, best_opt["pu"], best_opt["pv"], pickup_coords, roadmap
            )
        pickup_prefix = [int(best_opt["pu"]), int(best_opt["pv"])]

    path_to_dropoff = list(best_opt["p2d_path"])
    if final_du == best_opt["du"] and final_dv != best_opt["dv"]:
        path_to_dropoff = _align_trailing_sibling_edge(
            path_to_dropoff, final_du, final_dv, dropoff_coords, roadmap
        )

    return {
        "pickup_coords": [float(pickup_coords[0]), float(pickup_coords[1])],
        "dropoff_coords": [float(dropoff_coords[0]), float(dropoff_coords[1])],
        "path_to_pickup": path_to_pickup,
        "pickup_prefix": pickup_prefix,
        "path_to_dropoff": path_to_dropoff,
        "dropoff_prefix": [int(final_du), int(final_dv)],
        "dropoff_next_node": int(final_dv),
        "dropoff_edge_idx": final_d_idx,
        "path_to_hub": path_to_hub,
    }


def evaluate_v2v_yield(
    self_id,
    self_pose,
    other_poses,
    now,
    yield_start_time,
    priority_until,
):
    """Determine if vehicle self_id should yield to avoid colliding with another vehicle.

    Differentiates same-direction car-following, perpendicular/merging crossing,
    and oncoming opposite-lane traffic (tight lateral corridor because opposite
    lanes are only ~0.25-0.28m apart center-to-center).

    Includes a mutual-yield deadlock breaker giving lower actor_id temporary
    right-of-way after V2V_DEADLOCK_TIMEOUT_S.

    Returns:
        tuple: (should_yield, blocking_id, new_yield_start_time, new_priority_until)
    """
    if now < priority_until:
        return False, None, 0.0, priority_until

    sx, sy, sth = float(self_pose[0]), float(self_pose[1]), float(self_pose[2])
    fwd = np.array([math.cos(sth), math.sin(sth)], dtype=float)
    left = np.array([-math.sin(sth), math.cos(sth)], dtype=float)

    blocking_id = None
    mutual_lock_with_higher_id = False

    for other_id, info in other_poses.items():
        if other_id == self_id or info is None:
            continue
        ox, oy, oth = float(info["x"]), float(info["y"]), float(info["th"])
        rel = np.array([ox - sx, oy - sy], dtype=float)
        long_dist = float(np.dot(rel, fwd))
        if long_dist <= V2V_MIN_LONG_DIST:
            continue

        lat_dist = abs(float(np.dot(rel, left)))
        other_fwd = np.array([math.cos(oth), math.sin(oth)], dtype=float)
        heading_dot = float(np.dot(fwd, other_fwd))

        if heading_dot > 0.5:
            hazard = (long_dist < V2V_STOP_DIST_SAME_DIR) and (lat_dist < V2V_LAT_SAME_DIR)
        elif heading_dot < -0.5:
            hazard = (long_dist < V2V_STOP_DIST_ONCOMING) and (lat_dist < V2V_LAT_ONCOMING)
        else:
            hazard = (long_dist < V2V_STOP_DIST_CROSSING) and (lat_dist < V2V_LAT_CROSSING)

        if hazard:
            blocking_id = other_id
            if info.get("yielding_to") == self_id and self_id < other_id:
                mutual_lock_with_higher_id = True
            break

    if blocking_id is None:
        return False, None, 0.0, priority_until

    if yield_start_time == 0.0:
        yield_start_time = now

    if mutual_lock_with_higher_id and (now - yield_start_time) >= V2V_DEADLOCK_TIMEOUT_S:
        return False, None, 0.0, now + V2V_PRIORITY_CLEAR_S

    return True, blocking_id, yield_start_time, priority_until
