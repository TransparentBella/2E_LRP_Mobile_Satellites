# Reproduction Audit

## Audit question

Was this project able to reproduce the paper **strictly**?

## Short answer

Not fully, and this is documented on purpose.

## Strictly reproduced

- The problem structure: `MD`, `CD`, `CP`, customers, `CT`, `CF`.
- The stated objective categories.
- The stated synchronization assumption `CT` and `CF` meet at `CD/CP`.
- The stated `CSNS` building blocks.
- The sequential parameter tuning idea for `nCT` and `nCF`.
- A Gurobi MILP validation model for small instances.

## Not strictly reproduced

- The exact benchmark instances from the paper are not present in the workspace.
- The teacher workbook is structurally different from the paper's instances.
- The paper's published tables against `CPLEX` and `LNS-2E` are therefore not reproduced numerically here.
- Some equation indices in the PDF are noisy after text extraction, so the compact MILP is a faithful structured implementation, not a literal symbol-by-symbol copy of every printed equation.

## Final judgment

This directory is a **transparent, paper-aligned engineering reproduction**, not a claim of exact benchmark replication of every numerical result in the article.
