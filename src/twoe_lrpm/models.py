from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import json
import math


@dataclass
class Node:
    node_id: str
    x: float
    y: float
    fixed_cost: float = 0.0
    demand: float = 0.0
    capacity: float = 0.0


@dataclass
class Instance:
    name: str
    md: Node
    cds: list[Node]
    cps: list[Node]
    customers: list[Node]
    ct_capacity: float
    cf_capacity: float
    ct_fixed_cost: float
    cf_fixed_cost: float
    distance_scale: float = 1.0
    time_scale: float = 1.0
    seed: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def node_map(self) -> dict[str, Node]:
        nodes = [self.md, *self.cds, *self.cps, *self.customers]
        return {node.node_id: node for node in nodes}

    def distance(self, left: str, right: str) -> float:
        node_map = self.node_map()
        a = node_map[left]
        b = node_map[right]
        return self.distance_scale * math.hypot(a.x - b.x, a.y - b.y)

    def time(self, left: str, right: str) -> float:
        return self.time_scale * self.distance(left, right)

    def demand_by_customer(self) -> dict[str, float]:
        return {node.node_id: node.demand for node in self.customers}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def from_json(path: str | Path) -> "Instance":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        raw["md"] = Node(**raw["md"])
        raw["cds"] = [Node(**node) for node in raw["cds"]]
        raw["cps"] = [Node(**node) for node in raw["cps"]]
        raw["customers"] = [Node(**node) for node in raw["customers"]]
        return Instance(**raw)


@dataclass
class Route:
    vehicle_id: str
    stops: list[str]
    load: float
    cost: float


@dataclass
class Solution:
    instance_name: str
    method: str
    objective: float
    operating_cost: float
    routing_cost: float
    open_cds: list[str]
    open_cps: list[str]
    used_ct: list[str]
    used_cf: list[str]
    ct_routes: list[Route]
    cf_routes: list[Route]
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass
class CSNSConfig:
    n_cd: int
    n_ct: int
    n_cf: int
    itmax: int = 20
    hmax: int = 5
    gmax: int = 20
    intensity: int = 20
    parameter_search_repeats: int = 30
    random_seed: int = 0
