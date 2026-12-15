import importlib
import os
import sys
import numpy as np
from RCAIDE.Library.Methods.Geometry.LOPA.compute_layout_of_passenger_accommodations import compute_layout_of_passenger_accommodations
from RCAIDE.Library.Components.Fuselages.Cabins import Side_Cabin

# ----------------------------------------------------------------------------------------------------------------------
# Cabin: RCAIDE LOPA -> grid
# ----------------------------------------------------------------------------------------------------------------------
# Grid cell types:
#   S : seat              (passenger start; lateral moves, or fore/aft into an exit-row passage)
#   s : empty seat        (same moves as S)
#   - : no object         (column from another row; lateral moves skip over it)
#   A : aisle             (all moves)
#   . : open floor        (door rows, cross-aisles where the aisle columns change; all moves)
#   P : exit-row passage  (open floor to a Type III pair; all moves, entered fore/aft from the adjacent seats)
#   X : exit door         (goal)
#   # : blocked           (galley, lavatory, outside cabin)
# LOPA object_coordinates columns: 2 x, 3 y, 5 length, 6 width, 9 economy class, 10 seat, 11 emergency-exit row, 12 galley/lav,
# 13 type-A exit row
#
# Structural wall: a side cabin without a side aisle (side_aisle False) is separated from the cabin inboard of it by a wall
# alongside its economy section (assumption, from the BWB centerbody structure); the business section and the door rows
# stay open. A side cabin with side_aisle True (e.g. the D8) has an aisle there instead.

AIRCRAFT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'RESEARCH', 'Aircraft')  # CODES/RESEARCH/Aircraft


def load_cabin_component(folder, module):
    """Import the vehicle from RESEARCH/Aircraft and return the component holding the cabin, with its LOPA computed."""
    sys.path.insert(0, os.path.join(AIRCRAFT_DIR, folder))
    vehicle = importlib.import_module(module).vehicle_setup()
    # the cabin is on a fuselage (tube-and-wing) or on the main wing (BWB)
    for component in list(vehicle.fuselages) + list(vehicle.wings):
        if len(getattr(component, 'cabins', [])) > 0:
            compute_layout_of_passenger_accommodations(component)
            return component
    raise ValueError(f"{module} has no component with a cabin")


def cluster(values, tol):
    """Group sorted values closer than tol; returns the mean of each group."""
    # walk the sorted values and start a new group at every gap of at least tol
    values = np.sort(values)
    groups = [[values[0]]]
    for v in values[1:]:
        if v - groups[-1][-1] < tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return np.array([np.mean(g) for g in groups])


def lopa_to_cabin(component, params):
    """Convert the RCAIDE layout of passenger accommodations of a fuselage or BWB wing into a cabin grid with physical
    row/column positions, structural walls, and exits named and typed from the RCAIDE exits (e.g. front_exit_L, Type_B)."""
    layout = component.layout_of_passenger_accommodations
    lopa   = np.asarray(layout.object_coordinates)
    tol    = params['cluster_tol']

    # cabin of every LOPA object (the layout stacks the cabins in order), and the side cabins walled off from the cabin inboard
    counts   = [len(cabin.layout_of_passenger_accommodations.object_coordinates) for cabin in component.cabins]
    cabin_of = np.repeat(np.arange(len(counts)), counts)
    walled   = [isinstance(cabin, Side_Cabin) and not cabin.side_aisle for cabin in component.cabins]
    if len(cabin_of) != len(lopa):
        raise ValueError("the cabin layouts do not add up to the component layout; recompute the LOPA")

    # rows: one per LOPA row, plus an open passage ahead of every emergency-exit row
    row_x = cluster(lopa[:, 2], tol)
    obj_i = np.abs(lopa[:, 2][:, None] - row_x[None, :]).argmin(axis=1)
    rows  = []                                     # (x, object indices, kind)
    for i, x in enumerate(row_x):
        objs = np.where(obj_i == i)[0]
        if lopa[objs, 11].any() and i > 0:
            rows.append((0.5 * (row_x[i - 1] + x), objs, 'passage'))
        kind = 'door' if lopa[objs, 13].all() else 'galley' if lopa[objs, 12].all() else 'seats'
        rows.append((x, objs, kind))

    # columns: object centres and aisle centres, plus a wall column on each side for doors
    centres = [lopa[:, 3]]
    for _, objs, _ in rows:
        o    = objs[np.argsort(lopa[objs, 3])]
        gap  = np.diff(lopa[o, 3]) - 0.5 * (lopa[o[1:], 6] + lopa[o[:-1], 6])
        mids = 0.5 * (lopa[o[1:], 3] + lopa[o[:-1], 3])
        centres.append(mids[gap > params['aisle_min_gap']])
    col_y = cluster(np.concatenate(centres), tol)
    wall  = lopa[:, 6].max()
    col_y = np.concatenate([[col_y[0] - wall], col_y, [col_y[-1] + wall]])

    # fill the grid row by row; everything starts as blocked
    grid       = np.full((len(rows), len(col_y)), '#')
    exits      = {}
    exit_types = {}
    for r, (x, objs, kind) in enumerate(rows):
        # objects of this row, left to right, and their grid columns
        o    = objs[np.argsort(lopa[objs, 3])]
        cols = np.abs(lopa[o, 3][:, None] - col_y[None, :]).argmin(axis=1)
        if len(set(cols)) < len(cols):
            raise ValueError(f"two LOPA objects share a grid column in row x = {x:.2f} m; reduce cluster_tol")
        lo, hi = cols.min(), cols.max()

        # fill between objects: one aisle cell at the centre of a wide gap, otherwise no space (seat rows) or wall (galley rows)
        narrow = {'seats': '-', 'galley': '#'}.get(kind, '.')
        for a, b, oa, ob in zip(cols[:-1], cols[1:], o[:-1], o[1:]):
            gap = lopa[ob, 3] - lopa[oa, 3] - 0.5 * (lopa[oa, 6] + lopa[ob, 6])
            if wall_between(oa, ob, lopa, cabin_of, walled):
                grid[r, a + 1:b] = '#'
            elif gap > params['aisle_min_gap']:
                grid[r, a + 1:b] = '-'
                grid[r, a + 1 + np.abs(col_y[a + 1:b] - 0.5 * (lopa[oa, 3] + lopa[ob, 3])).argmin()] = 'A'
            else:
                grid[r, a + 1:b] = narrow
        # the objects themselves: seat, galley/lavatory, or open floor
        for c, k in zip(cols, o):
            grid[r, c] = 'S' if lopa[k, 10] else '#' if lopa[k, 12] else '.'

        # door rows and exit-row passages: open floor across, with an exit in the wall column on each side
        if kind in ('door', 'passage'):
            grid[r, lo:hi + 1] = 'P' if kind == 'passage' else '.'
            grid[r, lo - 1] = grid[r, hi + 1] = 'X'

            # the RCAIDE exit at this row: a door at the row itself, a Type III at the seat row behind the passage
            station_x = x if kind == 'door' else row_x[np.searchsorted(row_x, x)]
            station   = exit_station(layout, station_x, floor_level=(kind == 'door'))
            name      = station.tag
            while name + '_L' in exits:
                name += '_'
            for side, col in [('L', lo - 1), ('R', hi + 1)]:
                exits[f'{name}_{side}']      = (r, int(col))
                exit_types[f'{name}_{side}'] = station.exit_type

    # cross-aisle wherever the aisle columns change between adjacent seat or galley rows (e.g. a class boundary)
    row_x = [x for x, _, _ in rows]
    kinds = [kind for _, _, kind in rows]
    r = 0
    while r < len(grid) - 1:
        aisles_here, aisles_next = set(np.where(grid[r] == 'A')[0]), set(np.where(grid[r + 1] == 'A')[0])
        if kinds[r] in ('seats', 'galley') and kinds[r + 1] in ('seats', 'galley') and aisles_here and aisles_next and aisles_here != aisles_next:
            open_cols = np.where((grid[r] != '#') | (grid[r + 1] != '#'))[0]
            cross     = np.full(grid.shape[1], '#')
            cross[open_cols.min():open_cols.max() + 1] = '.'
            grid = np.insert(grid, r + 1, cross, axis=0)
            row_x.insert(r + 1, 0.5 * (row_x[r] + row_x[r + 1]))
            kinds.insert(r + 1, 'cross_aisle')
            exits = {n: (i + 1 if i > r else i, j) for n, (i, j) in exits.items()}
            r += 1
        r += 1

    return {'grid': grid, 'x': np.array(row_x), 'y': col_y, 'exits': exits, 'exit_types': exit_types}


def wall_between(oa, ob, lopa, cabin_of, walled):
    """True if a structural wall separates neighbouring LOPA objects oa and ob: they are in different cabins, one of them a
    side cabin without a side aisle, and both are in the economy section."""
    if cabin_of[oa] == cabin_of[ob]:
        return False
    return (walled[cabin_of[oa]] or walled[cabin_of[ob]]) and lopa[oa, 9] == 1 and lopa[ob, 9] == 1


def exit_station(layout, x, floor_level):
    """The RCAIDE exit pair of the given kind nearest to station x."""
    stations = [s for s in layout.exits if s.floor_level == floor_level]
    return min(stations, key=lambda s: abs(float(s.x) - x))


def print_grid(cabin):
    """Print the cabin grid, one character per cell."""
    print('\n'.join(''.join(row) for row in cabin['grid']), '\n')


def block_exits(cabin, names):
    """Return a copy of the cabin with the named exits made impassable."""
    grid = cabin['grid'].copy()
    for name in names:
        grid[cabin['exits'][name]] = '#'
    exits = {n: c for n, c in cabin['exits'].items() if n not in names}
    return dict(cabin, grid=grid, exits=exits)


def certification_exits(cabin):
    """Exits blocked for the certification case: one of each left/right pair, alternating sides (half of all exits)."""
    # exit pairs from nose to tail; block L, R, L, ...
    pairs = sorted({name[:-2] for name in cabin['exits']}, key=lambda p: cabin['exits'][p + '_L'][0])
    return [f"{p}_{'L' if k % 2 == 0 else 'R'}" for k, p in enumerate(pairs)]


def exit_type(cabin, cell, params):
    """Parameter key of an exit cell: 'overwing' (Type II, III, IV), 'dual_lane' (floor-level with a dual-lane slide) or
    'floor_level' (single-lane slide)."""
    name   = next(n for n, c in cabin['exits'].items() if c == cell)
    e_type = cabin['exit_types'][name]
    if e_type in ('Type_II', 'Type_III', 'Type_IV'):
        return 'overwing'
    return 'dual_lane' if e_type in params['dual_lane_exits'] else 'floor_level'


def find_cells(grid, char):
    """Return (i,j) of every cell matching char."""
    return [(int(i), int(j)) for i, j in np.argwhere(grid == char)]
