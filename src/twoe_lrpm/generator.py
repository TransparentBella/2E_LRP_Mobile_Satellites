from __future__ import annotations

from .models import Instance, Node
import math
import random


def _jittered_circle(
    prefix: str,
    count: int,
    radius: float,
    center_x: float,
    center_y: float,
    rng: random.Random,
    jitter: float,
    fixed_low: float = 0.0,
    fixed_high: float = 0.0,
    capacity_low: float = 0.0,
    capacity_high: float = 0.0,
) -> list[Node]:
    nodes: list[Node] = []
    for idx in range(1, count + 1):
        angle = 2.0 * math.pi * idx / max(1, count)
        x = center_x + radius * math.cos(angle) + rng.uniform(-jitter, jitter)
        y = center_y + radius * math.sin(angle) + rng.uniform(-jitter, jitter)
        nodes.append(
            Node(
                node_id=f"{prefix}{idx}",
                x=x,
                y=y,
                fixed_cost=rng.uniform(fixed_low, fixed_high) if fixed_high else 0.0,
                capacity=rng.uniform(capacity_low, capacity_high) if capacity_high else 0.0,
            )
        )
    return nodes


def _clustered_customers(
    count: int,
    cluster_centers: list[tuple[float, float]],
    rng: random.Random,
    demand_low: float,
    demand_high: float,
) -> list[Node]:
    customers: list[Node] = []
    for idx in range(1, count + 1):
        cx, cy = cluster_centers[(idx - 1) % len(cluster_centers)]
        x = rng.gauss(cx, 6.0)
        y = rng.gauss(cy, 6.0)
        customers.append(
            Node(
                node_id=f"C{idx}",
                x=x,
                y=y,
                demand=rng.uniform(demand_low, demand_high),
            )
        )
    return customers


def generate_benchmark_like_instance(
    name: str,
    n_cd_candidates: int,
    n_cp_candidates: int,
    n_customers: int,
    seed: int,
) -> Instance:
    rng = random.Random(seed)
    md = Node(node_id="D1", x=-40.0, y=-40.0)

    # CDs are placed around the city perimeter, reflecting possible urban garages.
    cds = _jittered_circle(
        prefix="S",
        count=n_cd_candidates,
        radius=34.0,
        center_x=40.0,
        center_y=40.0,
        rng=rng,
        jitter=5.0,
        fixed_low=1600.0,
        fixed_high=2800.0,
        capacity_low=150.0,
        capacity_high=300.0,
    )

    # CPs are concentrated closer to dense customer zones so k-means can select them.
    cps = _jittered_circle(
        prefix="P",
        count=n_cp_candidates,
        radius=16.0,
        center_x=45.0,
        center_y=45.0,
        rng=rng,
        jitter=8.0,
        fixed_low=50.0,
        fixed_high=120.0,
    )

    cluster_centers = [
        (35.0, 62.0),
        (60.0, 58.0),
        (58.0, 30.0),
        (30.0, 28.0),
    ]
    customers = _clustered_customers(
        count=n_customers,
        cluster_centers=cluster_centers,
        rng=rng,
        demand_low=7.0,
        demand_high=12.0,
    )

    # Capacities are intentionally chosen so multiple CF routes require replenishment at CP.
    return Instance(
        name=name,
        md=md,
        cds=cds,
        cps=cps,
        customers=customers,
        ct_capacity=120.0,
        cf_capacity=26.0,
        ct_fixed_cost=480.0,
        cf_fixed_cost=85.0,
        seed=seed,
        metadata={
            "source": "synthetic-paper-aligned",
            "design_goal": "trigger CP insertion and CT/CF synchronization",
            "paper_alignment": [
                "single MD",
                "candidate CDs",
                "candidate CPs",
                "travel time equals distance",
                "CF capacity is tight enough to force CP usage",
            ],
        },
    )
