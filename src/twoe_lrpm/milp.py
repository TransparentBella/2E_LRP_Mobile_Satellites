from __future__ import annotations

from collections import defaultdict
import itertools

import gurobipy as gp
from gurobipy import GRB

from .models import CSNSConfig, Instance, Solution


def _node_ids(nodes) -> list[str]:
    return [node.node_id for node in nodes]


def solve_compact_milp(instance: Instance, config: CSNSConfig, time_limit: int = 300) -> Solution:
    model = gp.Model("2E-LRP-MS-compact")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit

    D = instance.md.node_id
    S = _node_ids(instance.cds)
    P = _node_ids(instance.cps)
    Z = _node_ids(instance.customers)
    S_dummy = [f"{cd}_end" for cd in S]
    W = [f"w{idx}" for idx in range(1, config.n_cf + 1)]
    V = [f"v{idx}" for idx in range(1, config.n_ct + 1)]
    demand = instance.demand_by_customer()
    big_m = max(1000.0, sum(demand.values()) + instance.ct_capacity + instance.cf_capacity)

    node_map = instance.node_map()
    for cd, dummy in zip(S, S_dummy):
        node_map[dummy] = node_map[cd]

    N1 = [D, *S, *P]
    A1 = [(i, j) for i in N1 for j in N1 if i != j]
    N2_start = S
    N2_mid = [*P, *Z]
    N2_end = S_dummy
    A2 = []
    for i in [*N2_start, *N2_mid]:
        for j in [*N2_mid, *N2_end]:
            if i == j:
                continue
            if i in P and j in P:
                continue
            if i in S and j in S_dummy:
                A2.append((i, j))
            elif j in N2_end or j in N2_mid:
                A2.append((i, j))

    y_s = model.addVars(S, vtype=GRB.BINARY, name="y_s")
    y_p = model.addVars(P, vtype=GRB.BINARY, name="y_p")
    y_v = model.addVars(V, vtype=GRB.BINARY, name="y_v")
    y_w = model.addVars(W, vtype=GRB.BINARY, name="y_w")
    x_v = model.addVars(V, A1, vtype=GRB.BINARY, name="x_v")
    x_w = model.addVars(W, A2, vtype=GRB.BINARY, name="x_w")
    f_w = model.addVars(W, [*S, *P, *Z], lb=0.0, ub=instance.cf_capacity, name="f_w")

    model.setObjective(
        gp.quicksum(node_map[s].fixed_cost * y_s[s] for s in S)
        + gp.quicksum(node_map[p].fixed_cost * y_p[p] for p in P)
        + gp.quicksum(instance.ct_fixed_cost * y_v[v] for v in V)
        + gp.quicksum(instance.cf_fixed_cost * y_w[w] for w in W)
        + gp.quicksum(instance.distance(i, j) * x_v[v, i, j] for v in V for i, j in A1)
        + gp.quicksum(instance.distance(i.replace("_end", ""), j.replace("_end", "")) * x_w[w, i, j] for w in W for i, j in A2),
        GRB.MINIMIZE,
    )

    for w in W:
        model.addConstr(gp.quicksum(x_w[w, i, j] for i, j in A2 if i in S) == y_w[w], name=f"cf_start_{w}")
        model.addConstr(gp.quicksum(x_w[w, i, j] for i, j in A2 if j in S_dummy) == y_w[w], name=f"cf_end_{w}")
        for j in [*P, *Z]:
            model.addConstr(
                gp.quicksum(x_w[w, i, j] for i, jj in A2 if jj == j)
                == gp.quicksum(x_w[w, j, k] for ii, k in A2 if ii == j),
                name=f"cf_flow_{w}_{j}",
            )

    for j in S:
        model.addConstr(gp.quicksum(x_w[w, i, j] for w in W for i, jj in A2 if jj == j) <= y_s[j], name=f"open_cd_in_{j}")
        model.addConstr(gp.quicksum(x_w[w, j, k] for w in W for ii, k in A2 if ii == j) <= config.n_cf * y_s[j], name=f"open_cd_out_{j}")
    for j in P:
        model.addConstr(gp.quicksum(x_w[w, i, j] for w in W for i, jj in A2 if jj == j) <= config.n_cf * y_p[j], name=f"open_cp_{j}")
    for j in Z:
        model.addConstr(gp.quicksum(x_w[w, i, j] for w in W for i, jj in A2 if jj == j) == 1, name=f"visit_customer_{j}")

    for v in V:
        model.addConstr(gp.quicksum(x_v[v, D, j] for j in N1 if j != D) == y_v[v], name=f"ct_start_{v}")
        model.addConstr(gp.quicksum(x_v[v, i, D] for i in N1 if i != D) == y_v[v], name=f"ct_end_{v}")
        for j in [*S, *P]:
            model.addConstr(
                gp.quicksum(x_v[v, i, j] for i in N1 if i != j)
                == gp.quicksum(x_v[v, j, k] for k in N1 if k != j),
                name=f"ct_flow_{v}_{j}",
            )
    for j in S:
        model.addConstr(gp.quicksum(x_v[v, i, j] for v in V for i in N1 if i != j) <= config.n_ct * y_s[j], name=f"ct_open_cd_{j}")
    for j in P:
        model.addConstr(gp.quicksum(x_v[v, i, j] for v in V for i in N1 if i != j) <= config.n_ct * y_p[j], name=f"ct_open_cp_{j}")
    for j in S:
        model.addConstr(gp.quicksum(x_v[v, i, j] for v in V for i in N1 if i != j) >= y_s[j], name=f"ct_cover_cd_{j}")
    for j in P:
        model.addConstr(gp.quicksum(x_v[v, i, j] for v in V for i in N1 if i != j) >= y_p[j], name=f"ct_cover_cp_{j}")

    for w in W:
        for j in Z:
            incoming_from_reload = gp.quicksum(x_w[w, i, j] for i in [*S, *P] if (i, j) in A2)
            incoming_from_customer = gp.quicksum(x_w[w, i, j] for i in Z if (i, j) in A2)
            model.addConstr(
                f_w[w, j] <= instance.cf_capacity - demand[j] + big_m * (1 - incoming_from_reload),
                name=f"cf_load_reset_{w}_{j}",
            )
            model.addConstr(
                f_w[w, j]
                <= gp.quicksum(f_w[w, i] for i in Z if (i, j) in A2)
                - demand[j]
                + big_m * (1 - incoming_from_customer),
                name=f"cf_load_carry_{w}_{j}",
            )
        for i in Z:
            for j in [*P, *S_dummy]:
                if (i, j) in A2:
                    model.addConstr(f_w[w, i] >= demand[i] * x_w[w, i, j], name=f"cf_feasible_last_{w}_{i}_{j}")

    model.optimize()
    if model.SolCount == 0:
        raise RuntimeError("Gurobi did not return a feasible solution.")

    open_cds = [s for s in S if y_s[s].X > 0.5]
    open_cps = [p for p in P if y_p[p].X > 0.5]
    used_ct = [v for v in V if y_v[v].X > 0.5]
    used_cf = [w for w in W if y_w[w].X > 0.5]

    return Solution(
        instance_name=instance.name,
        method="Gurobi-compact-MILP",
        objective=model.ObjVal,
        operating_cost=sum(node_map[s].fixed_cost for s in open_cds)
        + sum(node_map[p].fixed_cost for p in open_cps)
        + len(used_ct) * instance.ct_fixed_cost
        + len(used_cf) * instance.cf_fixed_cost,
        routing_cost=model.ObjVal,
        open_cds=open_cds,
        open_cps=open_cps,
        used_ct=used_ct,
        used_cf=used_cf,
        ct_routes=[],
        cf_routes=[],
        metrics={
            "status": int(model.Status),
            "mip_gap": float(model.MIPGap) if model.SolCount else None,
            "time_limit_seconds": time_limit,
            "note": "Compact paper-structured MILP with documented interpretive choices.",
        },
    )
