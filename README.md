# LOPAX

Seating-agnostic passenger egress model built on the RCAIDE layout of passenger accommodations (LOPA).

| File | Contents |
|---|---|
| `LOPAX/parameters.py` | model parameters and their sources |
| `LOPAX/cabin_grid.py` | RCAIDE LOPA to cabin grid, exits, certification scenario |
| `LOPAX/routing.py` | A*, Dijkstra and value-iteration routes on the grid |
| `LOPAX/simulation.py` | exit assignment, event-driven crowd simulation, Monte Carlo |
| `LOPAX/flexsim.py` | FAA CAMI FlexSim calibration case |
| `LOPAX/plots.py` | grid, Monte Carlo and to-scale LOPA plots |

## Use

Put this folder on the path and import the package:

```python
import sys
sys.path.insert(0, '/path/to/CODES/LOPAX')
import LOPAX
```

`cabin_grid.py` reads vehicle files from `CODES/RESEARCH/Aircraft`, next to this folder.

The paper, the studies, the validation and verification scripts, the function reference and the list of remaining
work are in `CODES/RESEARCH/23_LOPA`.

Moved out of `RESEARCH/23_LOPA/LOPAX` on 2026-12-15; its earlier history is in the RESEARCH repository.
