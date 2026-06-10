from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math
import random

from .kmeans import run_kmeans
from .models import CSNSConfig, Instance, Route, Solution


def _dist(instance: Instance, left: str, right: str) -> float:
    return instance.distance(left, right)


def _route_cost(instance: Instance, stops: list[str]) -> float:
    return sum(_dist(instance, stops[idx], stops[idx + 1]) for idx in range(len(stops) - 1))


def _roulette_select(weights: dict[str, float], take: int, rng: random.Random) -> list[str]:
    pool = dict(weights)
    selected: list[str] = []
    while pool and len(selected) < take:
        total = sum(pool.values())
        pivot = rng.random() * total
        cumulative = 0.0
        choice = next(iter(pool))
        for node_id, weight in pool.items():
            cumulative += weight
            if cumulative >= pivot:
                choice = node_id
                break
        selected.append(choice)
        pool.pop(choice, None)
    return selected


def _sns_order(instance: Instance, origin: str, customer_ids: list[str]) -> list[str]:
    if not customer_ids:
        return []
    if len(customer_ids) == 1:
        return customer_ids[:]
    ranked = sorted(customer_ids, key=lambda cid: _dist(instance, origin, cid))
    left = [ranked[0]]
    right = [ranked[1]]
    remaining = set(ranked[2:])
    while remaining:
        next_left = min(remaining, key=lambda cid: _dist(instance, left[-1], cid))
        next_right = min(remaining, key=lambda cid: _dist(instance, right[-1], cid))
        if _dist(instance, left[-1], next_left) <= _dist(instance, right[-1], next_right):
            left.append(next_left)
            remaining.remove(next_left)
        else:
            right.append(next_right)
            remaining.remove(next_right)
    right.reverse()
    return left + right


def _customer_demand(instance: Instance) -> dict[str, float]:
    return instance.demand_by_customer()


def _assign_customers(instance: Instance, open_cds: list[str]) -> dict[str, list[str]]:
    assignments = {cd: [] for cd in open_cds}
    for customer in instance.customers:
        best_cd = min(open_cds, key=lambda cd: _dist(instance, cd, customer.node_id))
        assignments[best_cd].append(customer.node_id)
    return assignments


def _build_second_echelon_routes(
    instance: Instance,
    assignments: dict[str, list[str]],
    n_cf: int,
) -> dict[str, list[list[str]]]:
    route_sets: dict[str, list[list[str]]] = {cd: [] for cd in assignments}
    active_cds = [cd for cd, customers in assignments.items() if customers]
    if not active_cds:
        return route_sets
    total_customers = sum(len(customers) for customers in assignments.values())
    remaining_cf = max(n_cf, len(active_cds))
    remaining_cds = len(active_cds)
    for cd in assignments:
        customers = assignments[cd]
        if not customers:
            continue
        proportional = round(len(customers) / max(1, total_customers) * max(n_cf, len(active_cds)))
        reserve = max(0, remaining_cds - 1)
        cf_for_cd = min(max(1, proportional), max(1, remaining_cf - reserve))
        remaining_cf -= cf_for_cd
        remaining_cds -= 1
        ordered = _sns_order(instance, cd, customers)
        buckets: list[list[str]] = [[] for _ in range(cf_for_cd)]
        for idx, customer_id in enumerate(ordered):
            buckets[idx % cf_for_cd].append(customer_id)
        route_sets[cd] = [bucket for bucket in buckets if bucket]
    return route_sets


def _raw_route_cost(instance: Instance, origin: str, customers: list[str]) -> float:
    if not customers:
        return 0.0
    stops = [origin, *customers, origin]
    return _route_cost(instance, stops)


def _second_echelon_objective(instance: Instance, open_cds: list[str], routes: dict[str, list[list[str]]]) -> float:
    cost = sum(instance.node_map()[cd].fixed_cost for cd in open_cds)
    cf_count = 0
    for cd, route_list in routes.items():
        for route in route_list:
            cost += _raw_route_cost(instance, cd, route)
            cf_count += 1
    cost += cf_count * instance.cf_fixed_cost
    return cost


def _apply_local_move(instance: Instance, route_sets: dict[str, list[list[str]]], rng: random.Random) -> dict[str, list[list[str]]]:
    candidate = {cd: [route[:] for route in routes] for cd, routes in route_sets.items()}
    move = rng.choice(["selfinsert", "selfswap", "peerinsert", "peerswap"])
    route_refs = [(cd, idx) for cd, routes in candidate.items() for idx in range(len(routes)) if routes[idx]]
    if len(route_refs) < 1:
        return candidate

    if move in {"selfinsert", "selfswap"}:
        cd, idx = rng.choice(route_refs)
        route = candidate[cd][idx]
        if len(route) < 2:
            return candidate
        i, j = sorted(rng.sample(range(len(route)), 2))
        if move == "selfinsert":
            customer = route.pop(j)
            route.insert(i, customer)
        else:
            route[i], route[j] = route[j], route[i]
        candidate[cd][idx] = route
        return candidate

    if len(route_refs) < 2:
        return candidate
    (cd_a, idx_a), (cd_b, idx_b) = rng.sample(route_refs, 2)
    route_a = candidate[cd_a][idx_a]
    route_b = candidate[cd_b][idx_b]
    if not route_a or not route_b:
        return candidate
    ia = rng.randrange(len(route_a))
    ib = rng.randrange(len(route_b))
    if move == "peerinsert":
        customer = route_a.pop(ia)
        route_b.insert(ib, customer)
    else:
        route_a[ia], route_b[ib] = route_b[ib], route_a[ia]
    candidate[cd_a][idx_a] = route_a
    candidate[cd_b][idx_b] = route_b
    candidate[cd_a] = [route for route in candidate[cd_a] if route]
    candidate[cd_b] = [route for route in candidate[cd_b] if route]
    return candidate


def _optimize_second_echelon(
    instance: Instance,
    open_cds: list[str],
    route_sets: dict[str, list[list[str]]],
    gmax: int,
    intensity: int,
    seed: int,
) -> dict[str, list[list[str]]]:
    rng = random.Random(seed)
    best = {cd: [route[:] for route in routes] for cd, routes in route_sets.items()}
    best_obj = _second_echelon_objective(instance, open_cds, best)
    for _ in range(gmax * max(1, intensity)):
        candidate = _apply_local_move(instance, best, rng)
        candidate_obj = _second_echelon_objective(instance, open_cds, candidate)
        if candidate_obj < best_obj:
            best = candidate
            best_obj = candidate_obj
    return best


def _optimize_cd_locations(
    instance: Instance,
    open_cds: list[str],
    route_sets: dict[str, list[list[str]]],
    n_cf: int,
    rng: random.Random,
) -> tuple[list[str], dict[str, list[list[str]]]]:
    closed_cds = [cd.node_id for cd in instance.cds if cd.node_id not in open_cds]
    if not closed_cds:
        return open_cds, route_sets

    current_assignments = {
        customer_id: cd
        for cd, routes in route_sets.items()
        for route in routes
        for customer_id in route
    }
    current_obj = _second_echelon_objective(instance, open_cds, route_sets)
    best_open = open_cds[:]
    best_routes = {cd: [route[:] for route in routes] for cd, routes in route_sets.items()}

    open_scores = []
    for cd in open_cds:
        served = [customer_id for route in route_sets.get(cd, []) for customer_id in route]
        route_cost = sum(_raw_route_cost(instance, cd, route) for route in route_sets.get(cd, []))
        open_scores.append((instance.node_map()[cd].fixed_cost + route_cost, cd, served))
    open_scores.sort(reverse=True)
    _, worst_cd, served_customers = open_scores[0]
    if not served_customers:
        return best_open, best_routes

    centroid_x = sum(instance.node_map()[cid].x for cid in served_customers) / len(served_customers)
    centroid_y = sum(instance.node_map()[cid].y for cid in served_customers) / len(served_customers)
    ranked_closed = sorted(
        closed_cds,
        key=lambda cd: math.hypot(instance.node_map()[cd].x - centroid_x, instance.node_map()[cd].y - centroid_y),
    )
    candidates = ranked_closed[: min(3, len(ranked_closed))]
    rng.shuffle(candidates)

    for replacement in candidates:
        trial_open = [replacement if cd == worst_cd else cd for cd in open_cds]
        assignments = _assign_customers(instance, trial_open)
        trial_routes = _build_second_echelon_routes(instance, assignments, n_cf=n_cf)
        trial_obj = _second_echelon_objective(instance, trial_open, trial_routes)
        if trial_obj < current_obj:
            best_open = trial_open
            best_routes = trial_routes
            current_obj = trial_obj
    return best_open, best_routes


def _split_into_segments(instance: Instance, customers: list[str]) -> list[list[str]]:
    demand = _customer_demand(instance)
    segments: list[list[str]] = []
    current: list[str] = []
    running = 0.0
    for customer in customers:
        qty = demand[customer]
        if current and running + qty > instance.cf_capacity:
            segments.append(current)
            current = [customer]
            running = qty
        else:
            current.append(customer)
            running += qty
    if current:
        segments.append(current)
    return segments


def _select_cps_and_build_cf_routes(
    instance: Instance,
    route_sets: dict[str, list[list[str]]],
    open_cds: list[str],
    n_ct: int,
    seed: int,
) -> tuple[list[Route], list[str], dict[str, float], dict[str, list[dict[str, object]]]]:
    demand = _customer_demand(instance)
    raw_segments: list[dict[str, object]] = []
    ct_anchor_points = [(instance.node_map()[cd].x, instance.node_map()[cd].y) for cd in open_cds]
    route_id = 0
    for cd in open_cds:
        for customers in route_sets.get(cd, []):
            segments = _split_into_segments(instance, customers)
            route_id += 1
            if len(segments) <= 1:
                raw_segments.append(
                    {
                        "route_id": route_id,
                        "cd": cd,
                        "segments": segments,
                        "breakpoints": [],
                    }
                )
                continue
            breakpoints = []
            for segment in segments[:-1]:
                last_customer = segment[-1]
                node = instance.node_map()[last_customer]
                breakpoints.append((last_customer, (node.x, node.y)))
            raw_segments.append(
                {
                    "route_id": route_id,
                    "cd": cd,
                    "segments": segments,
                    "breakpoints": breakpoints,
                }
            )

    breakpoint_points = [point for route in raw_segments for _, point in route["breakpoints"]]
    if breakpoint_points:
        centroids = run_kmeans(breakpoint_points + ct_anchor_points, n_ct, seed)
        selected_cps: list[str] = []
        centroid_to_cp: dict[int, str] = {}
        for idx, centroid in enumerate(centroids):
            cp_id = min(
                (cp.node_id for cp in instance.cps if cp.node_id not in selected_cps),
                key=lambda node_id: math.hypot(instance.node_map()[node_id].x - centroid[0], instance.node_map()[node_id].y - centroid[1]),
            )
            centroid_to_cp[idx] = cp_id
            selected_cps.append(cp_id)
    else:
        centroids = []
        selected_cps = []
        centroid_to_cp = {}

    cf_routes: list[Route] = []
    ct_demand_by_node: dict[str, float] = defaultdict(float)
    sync_blueprint: dict[str, list[dict[str, object]]] = defaultdict(list)

    for route_idx, route in enumerate(raw_segments, start=1):
        cd = route["cd"]
        segments = route["segments"]
        breakpoints = route["breakpoints"]
        stops = [cd]
        shared_nodes = [cd]
        transferred_loads = []
        for segment_idx, segment in enumerate(segments):
            stops.extend(segment)
            transferred_loads.append(sum(demand[cid] for cid in segment))
            if segment_idx < len(segments) - 1 and selected_cps:
                breakpoint_customer, breakpoint_point = breakpoints[segment_idx]
                centroid_idx = min(range(len(centroids)), key=lambda idx: math.hypot(centroids[idx][0] - breakpoint_point[0], centroids[idx][1] - breakpoint_point[1]))
                cp_id = centroid_to_cp[centroid_idx]
                stops.append(cp_id)
                shared_nodes.append(cp_id)
        stops.append(cd)

        ct_demand_by_node[cd] += transferred_loads[0]
        for seg_idx in range(1, len(transferred_loads)):
            cp_node = shared_nodes[seg_idx]
            ct_demand_by_node[cp_node] += transferred_loads[seg_idx]

        segment_specs: list[dict[str, object]] = []
        current_shared = cd
        for seg_idx, segment in enumerate(segments):
            next_shared = shared_nodes[seg_idx + 1] if seg_idx + 1 < len(shared_nodes) else cd
            segment_path = [current_shared, *segment, next_shared]
            segment_specs.append(
                {
                    "from": current_shared,
                    "to": next_shared,
                    "customers": segment,
                    "travel": _route_cost(instance, segment_path),
                    "load": transferred_loads[seg_idx],
                }
            )
            current_shared = next_shared

        route_id_key = f"CF{route_idx}"
        sync_blueprint[cd].append(
            {
                "route_id": route_id_key,
                "shared_nodes": shared_nodes,
                "service_events": [
                    {"node": shared_nodes[idx], "load": transferred_loads[idx]}
                    for idx in range(len(transferred_loads))
                ],
                "segments": segment_specs,
            }
        )
        cf_routes.append(
            Route(
                vehicle_id=route_id_key,
                stops=stops,
                load=sum(transferred_loads),
                cost=_route_cost(instance, stops),
            )
        )

    return cf_routes, selected_cps, dict(ct_demand_by_node), dict(sync_blueprint)


def _build_ct_routes(
    instance: Instance,
    open_cds: list[str],
    sync_blueprint: dict[str, list[dict[str, object]]],
    ct_demand_by_node: dict[str, float],
    n_ct: int,
) -> list[Route]:
    task_sequences: list[list[dict[str, object]]] = []
    for cd in open_cds:
        for route_meta in sync_blueprint.get(cd, []):
            task_sequences.append(list(route_meta["service_events"]))
    if not task_sequences:
        return []

    routes: list[Route] = []
    queue = task_sequences[:]
    vehicle_index = 1
    while queue and vehicle_index <= max(1, n_ct):
        capacity_left = instance.ct_capacity
        stops = [instance.md.node_id]
        load = 0.0
        assigned_idx: list[int] = []
        served_counts: dict[str, int] = defaultdict(int)
        for seq_idx, sequence in enumerate(queue):
            seq_demand = sum(float(event["load"]) for event in sequence)
            if seq_demand > capacity_left and assigned_idx:
                continue
            stops.extend(str(event["node"]) for event in sequence)
            for event in sequence:
                served_counts[str(event["node"])] += 1
                load += float(event["load"])
            capacity_left -= seq_demand
            assigned_idx.append(seq_idx)
        stops.append(instance.md.node_id)
        routes.append(
            Route(
                vehicle_id=f"CT{vehicle_index}",
                stops=stops,
                load=load,
                cost=_route_cost(instance, stops),
            )
        )
        queue = [seq for idx, seq in enumerate(queue) if idx not in assigned_idx]
        vehicle_index += 1

    while queue:
        sequence = queue.pop(0)
        stops = [instance.md.node_id, *(str(event["node"]) for event in sequence), instance.md.node_id]
        load = sum(float(event["load"]) for event in sequence)
        routes.append(
            Route(
                vehicle_id=f"CT{len(routes) + 1}",
                stops=stops,
                load=load,
                cost=_route_cost(instance, stops),
            )
        )
    return routes


def _synchronize_routes(
    instance: Instance,
    ct_routes: list[Route],
    sync_blueprint: dict[str, list[dict[str, object]]],
) -> dict[str, object]:
    route_state = {
        meta["route_id"]: {
            "shared_nodes": meta["shared_nodes"],
            "segments": meta["segments"],
            "cursor": 0,
            "current_time": 0.0,
            "cf_wait": 0.0,
            "events": [],
        }
        for metas in sync_blueprint.values()
        for meta in metas
    }
    node_to_routes: dict[str, list[str]] = defaultdict(list)
    for route_id, state in route_state.items():
        for node in state["shared_nodes"]:
            node_to_routes[node].append(route_id)

    ct_wait_total = 0.0
    for ct_route in ct_routes:
        current_time = 0.0
        events = []
        for idx in range(1, len(ct_route.stops) - 1):
            prev_node = ct_route.stops[idx - 1]
            node = ct_route.stops[idx]
            current_time += instance.time(prev_node, node)
            cf_arrivals = []
            active_cf_routes: list[str] = []
            for route_id in node_to_routes.get(node, []):
                state = route_state[route_id]
                if state["cursor"] >= len(state["shared_nodes"]):
                    continue
                expected_node = state["shared_nodes"][state["cursor"]]
                if expected_node != node:
                    continue
                arrival = state["current_time"]
                if state["cursor"] > 0:
                    segment = state["segments"][state["cursor"] - 1]
                    arrival += segment["travel"]
                cf_arrivals.append(arrival)
                active_cf_routes.append(route_id)
            if cf_arrivals:
                departure = max([current_time, *cf_arrivals])
                ct_wait_total += departure - current_time
                current_time = departure
                for route_id, arrival in zip(active_cf_routes, cf_arrivals):
                    state = route_state[route_id]
                    state["cf_wait"] += departure - arrival
                    state["current_time"] = departure
                    state["events"].append({"node": node, "arrival": arrival, "departure": departure})
                    state["cursor"] += 1
            events.append({"node": node, "departure": current_time})
        ct_route_time = current_time + instance.time(ct_route.stops[-2], ct_route.stops[-1]) if len(ct_route.stops) > 1 else current_time
        events.append({"node": instance.md.node_id, "arrival_back": ct_route_time})
        ct_route.vehicle_id = ct_route.vehicle_id
        ct_route.cost = ct_route.cost
    return {
        "ct_wait_total": ct_wait_total,
        "cf_wait_total": sum(state["cf_wait"] for state in route_state.values()),
        "cf_sync": route_state,
    }


def solve_csns(instance: Instance, config: CSNSConfig) -> Solution:
    rng = random.Random(config.random_seed)
    cd_weights = {cd.node_id: 1.0 / max(1e-6, cd.fixed_cost) for cd in instance.cds}
    best_solution: Solution | None = None

    open_cds: list[str] = []
    route_sets: dict[str, list[list[str]]] = {}

    for iteration in range(config.itmax):
        if iteration < 1 or not open_cds:
            open_cds = _roulette_select(cd_weights, config.n_cd, rng)
            assignments = _assign_customers(instance, open_cds)
            route_sets = _build_second_echelon_routes(instance, assignments, config.n_cf)

        h = 1
        while h <= config.hmax:
            g = 0
            route_sets = _optimize_second_echelon(
                instance,
                open_cds,
                route_sets,
                gmax=config.gmax,
                intensity=config.intensity,
                seed=config.random_seed + iteration * 100 + h,
            )
            g += config.gmax
            if g >= config.gmax:
                open_cds, route_sets = _optimize_cd_locations(
                    instance,
                    open_cds,
                    route_sets,
                    n_cf=config.n_cf,
                    rng=rng,
                )
                assignments = _assign_customers(instance, open_cds)
                route_sets = _build_second_echelon_routes(instance, assignments, config.n_cf)
                h += 1

        cf_routes, open_cps, ct_demand_by_node, sync_blueprint = _select_cps_and_build_cf_routes(
            instance,
            route_sets,
            open_cds=open_cds,
            n_ct=config.n_ct,
            seed=config.random_seed + iteration,
        )
        ct_routes = _build_ct_routes(
            instance,
            open_cds=open_cds,
            sync_blueprint=sync_blueprint,
            ct_demand_by_node=ct_demand_by_node,
            n_ct=config.n_ct,
        )
        sync_metrics = _synchronize_routes(instance, ct_routes, sync_blueprint)

        operating_cost = (
            sum(instance.node_map()[cd].fixed_cost for cd in open_cds)
            + sum(instance.node_map()[cp].fixed_cost for cp in open_cps)
            + len(ct_routes) * instance.ct_fixed_cost
            + len(cf_routes) * instance.cf_fixed_cost
        )
        routing_cost = sum(route.cost for route in ct_routes) + sum(route.cost for route in cf_routes)

        solution = Solution(
            instance_name=instance.name,
            method="CSNS",
            objective=operating_cost + routing_cost,
            operating_cost=operating_cost,
            routing_cost=routing_cost,
            open_cds=open_cds[:],
            open_cps=open_cps[:],
            used_ct=[route.vehicle_id for route in ct_routes],
            used_cf=[route.vehicle_id for route in cf_routes],
            ct_routes=ct_routes,
            cf_routes=cf_routes,
            metrics={
                "iteration": iteration,
                "config": replace(config).__dict__,
                "paper_components": [
                    "FPS for CD selection",
                    "SNS route generation",
                    "selfinsert",
                    "selfswap",
                    "peerinsert",
                    "peerswap",
                    "CD re-optimization",
                    "k-means CP selection",
                    "CT/CF synchronization schedule",
                ],
                "ct_demand_by_node": ct_demand_by_node,
                "sync": sync_metrics,
            },
        )
        if best_solution is None or solution.objective < best_solution.objective:
            best_solution = solution

    assert best_solution is not None
    return best_solution


def sequential_parameter_search(
    instance: Instance,
    base_config: CSNSConfig,
    max_ct: int,
    max_cf: int,
) -> CSNSConfig:
    best = base_config
    best_solution = solve_csns(instance, best)

    for n_ct in range(1, max_ct + 1):
        candidate = replace(best, n_ct=n_ct)
        local_best = None
        for repeat in range(best.parameter_search_repeats):
            run_candidate = replace(candidate, random_seed=base_config.random_seed + repeat)
            solution = solve_csns(instance, run_candidate)
            if local_best is None or solution.objective < local_best.objective:
                local_best = solution
        assert local_best is not None
        if local_best.objective < best_solution.objective:
            best = candidate
            best_solution = local_best

    for n_cf in range(1, max_cf + 1):
        candidate = replace(best, n_cf=n_cf)
        local_best = None
        for repeat in range(best.parameter_search_repeats):
            run_candidate = replace(candidate, random_seed=base_config.random_seed + 100 + repeat)
            solution = solve_csns(instance, run_candidate)
            if local_best is None or solution.objective < local_best.objective:
                local_best = solution
        assert local_best is not None
        if local_best.objective < best_solution.objective:
            best = candidate
            best_solution = local_best

    return best
