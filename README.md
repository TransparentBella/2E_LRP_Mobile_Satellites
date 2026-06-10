# 2E-LRP-MS Reproduction

This directory reproduces the 2E-LRP-MS paper at an engineering level:

- a paper-structured compact Gurobi MILP for validation on small instances
- a CSNS implementation with the six components described in the paper:
  `FPS + SNS + selfinsert + selfswap + peerinsert + peerswap + k-means CP selection`
- a synthetic instance generator that matches the paper's required structure
- an optional adapter for the teacher workbook, clearly marked as non-strict

## Why synthetic instances are the strict path

The paper needs:

- `1` main depot `MD`
- candidate `CD`
- candidate `CP`
- customer coordinates
- travel time equal to distance

The teacher workbook only contains plants, depots, customers, and transport cost matrices. It does **not** contain candidate `CP` or coordinates, so it cannot be used as a one-to-one paper instance without extra assumptions.

## Layout

- `src/twoe_lrpm/models.py`: instance and solution data structures
- `src/twoe_lrpm/generator.py`: benchmark-like synthetic instance generator
- `src/twoe_lrpm/teacher_adapter.py`: optional workbook adapter
- `src/twoe_lrpm/csns.py`: heuristic reproduction
- `src/twoe_lrpm/milp.py`: compact Gurobi MILP
- `scripts/run_reproduction.py`: end-to-end runner
- `docs/paper_to_code.md`: paper-to-code mapping
- `docs/reproduction_audit.md`: strictness audit

## Environment

Use the project interpreter that already contains `gurobipy`:

```powershell
.\.venv311\python.exe .\2E-LRP-MS\scripts\run_reproduction.py --mode synthetic --customers 20 --cds 5 --cps 6 --seed 7
```

Teacher workbook mode:

```powershell
.\.venv311\python.exe .\2E-LRP-MS\scripts\run_reproduction.py --mode teacher --teacher-file .\data_100200400.xlsx --cps 12
```

Outputs are written to `2E-LRP-MS/outputs/`.
