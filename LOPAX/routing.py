import heapq
import itertools
import numpy as np
from LOPAX.cabin_grid import exit_type

# ----------------------------------------------------------------------------------------------------------------------
# Routing: minimum-time routes on the cabin grid
# ----------------------------------------------------------------------------------------------------------------------

FORWARD = (-1, 0)
AFT     = ( 1, 0)
LEFT    = ( 0,-1)
RIGHT   = ( 0, 1)


def neighbors(grid, cell):
    """Yield admissible (next_cell, heading) pairs from cell."""
    i, j     = cell
    n_i, n_j = grid.shape
    in_seat  = grid[i, j] in 'Ss'
    for di, dj in [FORWARD, AFT, LEFT, RIGHT]:
        ni, nj = i + di, j + dj
        # lateral moves skip '-' cells (columns that exist only in other rows)
        while di == 0 and 0 <= nj < n_j and grid[ni, nj] == '-':
            nj += dj
        if not (0 <= ni < n_i and 0 <= nj < n_j):
            continue
        target = grid[ni, nj]
        if target in '#-':
            continue
        if target in 'Ss' and di != 0:  # can't enter a seat row over a seat back
            continue
        if in_seat and di != 0 and target != 'P':  # seat backs block fore/aft moves, except into an exit-row passage
            continue
        yield (ni, nj), (di, dj)


def step_time(cabin, cell, nxt, heading, new_heading, params):
    """Time [s] to move cell -> nxt with given heading change."""
    grid = cabin['grid']
    # entering an exit takes one exit headway
    if grid[nxt] == 'X':
        return params['exit_headway'][exit_type(cabin, nxt, params)]
    # seat speed for any move into, out of or through a seat row, aisle speed otherwise
    seat_move = grid[cell] in 'Ss' or grid[nxt] in 'Ss'
    speed     = params['seat_speed'] if seat_move else params['aisle_speed']
    if new_heading[0] == 0:
        t = abs(cabin['y'][nxt[1]] - cabin['y'][cell[1]]) / speed
    else:
        t = abs(cabin['x'][nxt[0]] - cabin['x'][cell[0]]) / speed
    if heading is not None and new_heading != heading:
        t += params['turn_time']
    return t


def heuristic(cabin, cell, goals, params):
    """Admissible lower bound on time to the nearest goal."""
    # Manhattan distance at the fastest speed never overestimates the time
    v_max = max(params['aisle_speed'], params['seat_speed'])
    return min(abs(cabin['x'][cell[0]] - cabin['x'][g[0]]) + abs(cabin['y'][cell[1]] - cabin['y'][g[1]]) for g in goals) / v_max


def astar(cabin, start, goals, params, h_weight=1.0):
    """A* from start to the quickest of goals; returns (path, time) with state = (cell, heading); h_weight = 0 is Dijkstra."""
    goals       = set(goals)
    tie         = itertools.count()  # heap tie-breaker
    start_state = (start, None)
    open_heap   = [(h_weight * heuristic(cabin, start, goals, params), 0.0, next(tie), start_state)]
    came_from   = {start_state: None}
    g_score     = {start_state: 0.0}

    while open_heap:
        f, g, _, state = heapq.heappop(open_heap)
        cell, heading = state
        # skip stale heap entries
        if g > g_score[state]:
            continue
        # goal reached: walk back through came_from to build the path
        if cell in goals:
            path = []
            while state is not None:
                path.append(state[0])
                state = came_from[state]
            return path[::-1], g
        # relax every admissible move; the heading is part of the state so turn penalties are exact
        for nxt, new_heading in neighbors(cabin['grid'], cell):
            new_state = (nxt, new_heading)
            new_g     = g + step_time(cabin, cell, nxt, heading, new_heading, params)
            if new_g < g_score.get(new_state, np.inf):
                g_score[new_state]   = new_g
                came_from[new_state] = state
                heapq.heappush(open_heap, (new_g + h_weight * heuristic(cabin, nxt, goals, params), new_g, next(tie), new_state))
    return None, np.inf


def dijkstra(cabin, start, goals, params):
    """Dijkstra from start to the quickest of goals (A* with zero heuristic); returns (path, time)."""
    return astar(cabin, start, goals, params, h_weight=0.0)


def floor_field(cabin, goal, params):
    """Value iteration for time-to-exit [s] of every (cell, heading) state toward one goal."""
    grid     = cabin['grid']
    cells    = [(int(i), int(j)) for i, j in np.argwhere(~np.isin(grid, ['#', '-']))]
    headings = [None, FORWARD, AFT, LEFT, RIGHT]
    field    = {(c, h): (0.0 if c == goal else np.inf) for c in cells for h in headings}
    moves    = {c: list(neighbors(grid, c)) for c in cells}
    # sweep the Bellman update over all states until no value changes
    changed  = True
    while changed:
        changed = False
        for c in cells:
            if grid[c] == 'X':
                continue
            for h in headings:
                best = min((step_time(cabin, c, nxt, h, m, params) + field[(nxt, m)] for nxt, m in moves[c]), default=np.inf)
                if best < field[(c, h)]:
                    field[(c, h)] = best
                    changed       = True
    return field


def descend_field(cabin, field, start, goal, params):
    """Follow the steepest descent of a floor field from start; returns (path, time)."""
    state = (start, None)
    if not np.isfinite(field[state]):
        return None, np.inf
    # at each cell take the move with the smallest step time plus remaining field value
    path = [start]
    while state[0] != goal:
        cell, heading = state
        state = min(((nxt, m) for nxt, m in neighbors(cabin['grid'], cell)),
                    key=lambda s: step_time(cabin, cell, s[0], heading, s[1], params) + field[s])
        path.append(state[0])
    return path, field[(start, None)]


def route_astar(cabin, seats, goal, params):
    """Minimum-time routes from each seat to goal by A*."""
    return {s: astar(cabin, s, [goal], params) for s in seats}


def route_dijkstra(cabin, seats, goal, params):
    """Minimum-time routes from each seat to goal by Dijkstra."""
    return {s: dijkstra(cabin, s, [goal], params) for s in seats}


def route_value_iteration(cabin, seats, goal, params):
    """Minimum-time routes from each seat to goal by descending one shared floor field."""
    field = floor_field(cabin, goal, params)
    return {s: descend_field(cabin, field, s, goal, params) for s in seats}


ROUTERS = {
    'astar'          : route_astar,
    'dijkstra'       : route_dijkstra,
    'value_iteration': route_value_iteration,
}
