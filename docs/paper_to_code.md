# Paper To Code Mapping

Paper: *A two-echelon location routing problem with mobile satellites for last-mile delivery: mathematical formulation and clustering-based heuristic method*.

## Directly implemented from the paper

- Objective: facility cost + vehicle usage cost + routing cost.
- Node types: `MD`, `CD`, `CP`, customers.
- Vehicle types: `CT`, `CF`.
- Assumption `travel time = distance`.
- CSNS structure:
  - FPS for `CD` selection
  - SNS for route construction
  - four local searches: `selfinsert`, `selfswap`, `peerinsert`, `peerswap`
  - k-means-based `CP` selection
  - sequential search for `nCT` and `nCF`

## Implementation files

- `generator.py`
  - creates instances with the exact node roles required by the paper
- `csns.py`
  - `solve_csns`: full heuristic pipeline
  - `sequential_parameter_search`: sequential `nCT`, `nCF` tuning
- `milp.py`
  - compact paper-structured MILP for small-instance validation

## Minimal interpretive choices

Because the public paper text is available without official source code and PDF equation extraction is noisy, the following choices are documented explicitly:

- The MILP uses the paper's variable families and synchronization logic, but the second-echelon load propagation is coded with a compact equivalent form rather than a literal line-by-line transcription of the PDF symbols.
- `S'` dummy nodes are represented as `CD_end` copies.
- The teacher workbook adapter is not treated as strict reproduction because it lacks `CP` and coordinates.
- `k-means` is implemented manually to avoid adding extra dependencies.

## What is not claimed

- No claim is made that this reproduces the paper's exact numerical tables, because the modified Prodhon benchmark set used in the paper is not included in the workspace.
- No claim is made that the workbook adapter preserves the paper's benchmark geometry.
