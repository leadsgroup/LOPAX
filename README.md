<p align="center">
  <img src="docs/LOPAX_Logo.png" width=25% height=25%>
</p>

<p align="center">
  <a href="https://aerospace.illinois.edu">
    <img src="https://raw.githubusercontent.com/leadsgroup/RCAIDE_Website/main/assets/img/Illinois_logo_fullcolor_rgb.png" height="90">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.leadsresearchgroup.com">
    <img src="https://raw.githubusercontent.com/leadsgroup/RCAIDE_Website/main/assets/img/LEADS_logo_1.png" height="90">
  </a>
</p>

<p align="center">
  Developed at the <strong>University of Illinois Urbana-Champaign</strong><br>
  <a href="https://www.leadsresearchgroup.com"><strong>Laboratory for Emerging Aircraft Design and Systems (LEADS)</strong></a>
</p>

---

# LOPAX: Layout of Passenger Accommodations Optimization

LOPAX, the Layout of Passenger Accommodations Optimization code, simulates the emergency evacuation of an aircraft cabin. It reads the layout of passenger accommodations
(LOPA) and the typed emergency exits of an [RCAIDE](https://github.com/leadsgroup/RCAIDE_LEADS) vehicle, turns the
cabin into a grid, routes every passenger to an exit, and runs an event-driven crowd simulation, once or as a Monte
Carlo study. It does not assume a seating arrangement, so it applies to tube-and-wing and blended-wing-body cabins
alike.

## Table of Contents
- [Status](#status)
- [Code Architecture](#code-architecture)
- [Computational Workflow](#computational-workflow)
- [Validation](#validation)
- [Installing LOPAX](#installing-lopax)
- [Using LOPAX](#using-lopax)
- [Contributing](#contributing-to-lopax)
- [Roadmap](#roadmap)
- [License](#license)
- [Get in Touch](#get-in-touch)

## Status

LOPAX is research code under active development. It supports a conference paper in preparation, and its results
should be treated as preliminary until that work is complete. The package was moved out of the group's research
repository on 2026-12-15; its earlier history is there.

## Code Architecture

LOPAX is a single Python package.

| Module | Contents |
|---|---|
| `LOPAX/parameters.py` | model parameters, each with its source |
| `LOPAX/cabin_grid.py` | RCAIDE LOPA to cabin grid, exits, certification scenario |
| `LOPAX/routing.py` | A*, Dijkstra and value-iteration routes on the grid |
| `LOPAX/simulation.py` | exit assignment, event-driven crowd simulation, Monte Carlo |
| `LOPAX/flexsim.py` | FAA CAMI FlexSim calibration case |
| `LOPAX/plots.py` | grid, Monte Carlo and to-scale LOPA plots |

## Computational Workflow

```mermaid
flowchart LR
    V[RCAIDE vehicle<br>LOPA and exits] --> G[cabin_grid<br>grid, seats, exits]
    G --> R[routing<br>minimum-time routes]
    R --> A[simulation<br>exit assignment]
    A --> S[simulation<br>event-driven egress]
    S --> M[Monte Carlo<br>evacuation time statistics]
    M --> P[plots]
```

1. `cabin_grid` loads the cabin of an RCAIDE vehicle and builds the grid of seats, aisles and exits. The
   certification scenario blocks half of the exits.
2. `routing` finds the minimum-time route from every cell to every open exit.
3. `simulation` assigns each passenger an exit, advances the crowd event by event, and repeats the run with sampled
   passenger parameters for the Monte Carlo statistics.

## Validation

The validation and verification scripts are kept with the paper, in the research repository
(`RESEARCH/23_LOPA/Validation` and `RESEARCH/23_LOPA/Verification`).

| Case | Script | State on 2026-12-15 |
|---|---|---|
| Cabin walls and grid | `Verification/test_cabin_walls.py` | passes |
| FAA CAMI FlexSim calibration | `Validation/fit_flexsim.py` | stops with a deadlock at 127 s |
| Full-scale certification demonstration | `Validation/certification_demonstration_192.py` | not rerun for this move |

## Installing LOPAX

LOPAX needs RCAIDE and the group's research repository, which holds the vehicle files. Clone the three side by side:

```
CODES/
  RCAIDE_LEADS/
  RESEARCH/
  LOPAX/
```

```bash
git clone https://github.com/leadsgroup/LOPAX.git
```

`cabin_grid.py` reads vehicles from `RESEARCH/Aircraft`, next to the `LOPAX` folder.

## Using LOPAX

Put the repository folder on the path and import the package:

```python
import sys
sys.path.insert(0, '/path/to/CODES/LOPAX')
import LOPAX
```

`RESEARCH/23_LOPA/Studies/evacuation_study.py` runs one aircraft in detail and is the best place to start.

## Contributing to LOPAX

**Developers**
* Yair Guerrero
* Matthew Clarke

LOPAX is developed by the [Laboratory for Emerging Aircraft Design and Systems (LEADS)](https://www.leadsresearchgroup.com/)
in the Department of Aerospace Engineering at the University of Illinois Urbana-Champaign.

**Getting Involved**

LOPAX follows the conventions of RCAIDE: one purpose per function, documented inputs and outputs with their units,
a source for every parameter, and a verification or validation case for every change. Submit changes through a
[pull request](https://github.com/leadsgroup/LOPAX/pulls).

## Roadmap

- Complete the calibration and validation cases above.
- Bring the code into line with RCAIDE's coding style: file headers, docstrings in the RCAIDE format, and no values
  defined at module level.
- Move the model into RCAIDE as an analysis once it is validated.

## License

LOPAX is released under the GNU Affero General Public License, version 3, the same license as RCAIDE. See
[LICENSE](LICENSE).

Copyright (C) 2026 Laboratory for Emerging Aircraft Design and Systems (LEADS).

## Get in Touch

Report issues and request features via [GitHub Issues](https://github.com/leadsgroup/LOPAX/issues).
