from __future__ import annotations

from pathlib import Path
import math

import pandas as pd

from .models import Instance, Node


def _read_named_sheet(path: Path, sheet: str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    raw.columns = range(raw.shape[1])
    return raw


def adapt_teacher_workbook(path: str | Path, cp_count: int = 12) -> Instance:
    workbook = Path(path)
    i_df = _read_named_sheet(workbook, "I")
    j_df = _read_named_sheet(workbook, "J")
    k_df = _read_named_sheet(workbook, "K")
    c_df = _read_named_sheet(workbook, "C")
    d_df = _read_named_sheet(workbook, "D")

    plants = i_df.iloc[1:, :3].copy()
    plants.columns = ["plant_id", "capacity", "fixed_cost"]
    depots = j_df.iloc[1:, :3].copy()
    depots.columns = ["depot_id", "capacity", "fixed_cost"]
    customers = k_df.iloc[1:, :2].copy()
    customers.columns = ["customer_id", "demand"]

    md_row = plants.sort_values(["fixed_cost", "capacity"], ascending=[True, False]).iloc[0]
    md = Node(node_id="D1", x=0.0, y=0.0, fixed_cost=float(md_row["fixed_cost"]))

    cds: list[Node] = []
    radius = 50.0
    depot_count = len(depots)
    for idx, row in enumerate(depots.itertuples(index=False), start=1):
        angle = 2.0 * math.pi * idx / max(1, depot_count)
        cds.append(
            Node(
                node_id=f"S{idx}",
                x=radius * math.cos(angle),
                y=radius * math.sin(angle),
                fixed_cost=float(row.fixed_cost),
                capacity=float(row.capacity),
            )
        )

    cps: list[Node] = []
    for idx in range(1, cp_count + 1):
        angle = 2.0 * math.pi * idx / max(1, cp_count)
        cps.append(
            Node(
                node_id=f"P{idx}",
                x=35.0 * math.cos(angle),
                y=35.0 * math.sin(angle),
                fixed_cost=80.0,
            )
        )

    d_costs = d_df.iloc[1:, 1:].astype(float).to_numpy()
    depot_angles = [2.0 * math.pi * idx / max(1, depot_count) for idx in range(1, depot_count + 1)]
    customer_nodes: list[Node] = []
    for idx, row in enumerate(customers.itertuples(index=False), start=0):
        weights = d_costs[:, idx]
        best = int(weights.argmin())
        angle = depot_angles[best]
        customer_nodes.append(
            Node(
                node_id=f"C{idx + 1}",
                x=65.0 * math.cos(angle) + (idx % 7) * 1.7,
                y=65.0 * math.sin(angle) + (idx % 11) * 1.3,
                demand=float(row.demand),
            )
        )

    c_costs = c_df.iloc[1:, 1:].astype(float).to_numpy()
    approx_ct_cap = float(plants["capacity"].median())
    approx_cf_cap = max(20.0, float(customers["demand"].astype(float).median() * 4.0))
    return Instance(
        name=workbook.stem,
        md=md,
        cds=cds,
        cps=cps,
        customers=customer_nodes,
        ct_capacity=approx_ct_cap,
        cf_capacity=approx_cf_cap,
        ct_fixed_cost=float(c_costs.mean()),
        cf_fixed_cost=float(d_costs.mean() / 2.0),
        seed=0,
        metadata={
            "source": "teacher-workbook-adapter",
            "important_deviation": [
                "the workbook has no CP candidates or coordinates",
                "CP coordinates are synthetic",
                "customer coordinates are reconstructed heuristically from depot-customer costs",
                "this adapter is not the strict paper reproduction path",
            ],
        },
    )
