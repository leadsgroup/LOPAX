import time
import numpy as np
from LOPAX.cabin_grid import block_exits, exit_type, find_cells
from LOPAX.parameters import CERT_LIMIT,reaction_times,sample_passengers
from LOPAX.routing import ROUTERS, step_time
from heapq import heapify, heappush, heappop
import numpy as np


# ----------------------------------------------------------------------------------------------------------------------
# Exit assignment
# ----------------------------------------------------------------------------------------------------------------------
def assign_exits(cabin, params):
    """Route each seat to the exit minimizing walk time plus expected door queue (closest first), then balance exits."""
    seats  = find_cells(cabin['grid'], 'S')
    exits  = list(cabin['exits'].values())
    router = ROUTERS[params['routing']]

    # minimum-time route from every seat to every exit: routes[seat][e] = (path, time)
    per_e  = [router(cabin, seats, e, params) for e in exits]
    routes = {seat: [r[seat] for r in per_e] for seat in seats}

    door   = np.array([params['exit_headway'][exit_type(cabin, e, params)] for e in exits])
    # door = np.zeros(len(exits))
    order  = sorted(seats, key=lambda s: min(t for _, t in routes[s]))
    queue  = np.zeros(len(exits))
    paths  = {}
    for seat in order:
        score = np.array([t for _, t in routes[seat]]) + door * queue
        k     = int(np.argmin(score))
        if not np.isfinite(score[k]):
            raise RuntimeError(f"seat {seat} cannot reach any exit")
        queue[k]   += 1
        paths[seat] = routes[seat][k]
    # return paths
    return balance_exits(cabin, paths, routes, exits, params)

def balance_exits(cabin, paths, routes, exits, params):
    """Move passengers one at a time from the exit emptying last to the one emptying first while the nominal TET improves."""
    seats, exit_time = simulate(cabin, paths, params)
    best = exit_time.max()
    while True:
        # time the last passenger leaves through each exit
        last_out = np.zeros(len(exits))
        for k, seat in enumerate(seats):
            e           = exits.index(paths[seat][0][-1])
            last_out[e] = max(last_out[e], exit_time[k])
        slow, fast = int(np.argmax(last_out)), int(np.argmin(last_out))

        # candidates: passengers of the slow exit who can reach the fast one, smallest detours first
        movers = [s for s in seats if paths[s][0][-1] == exits[slow] and np.isfinite(routes[s][fast][1])]
        movers = sorted(movers, key=lambda s: routes[s][fast][1] - routes[s][slow][1])[:10]

        # accept the first move that lowers the TET; stop when none does
        for seat in movers:
            trial = {**paths, seat: routes[seat][fast]}
            trial_seats, trial_time = simulate(cabin, trial, params)
            if trial_time.max() < best:
                paths, seats, exit_time, best = trial, trial_seats, trial_time, trial_time.max()
                break
        else:
            return paths

# ----------------------------------------------------------------------------------------------------------------------
# Crowd simulation
# ----------------------------------------------------------------------------------------------------------------------
def move_time(cabin, path, idx, params):
    """Time [s] for the move path[idx] -> path[idx+1]."""
    new_heading = (path[idx + 1][0] - path[idx][0], path[idx + 1][1] - path[idx][1])
    heading     = None if idx == 0 else (path[idx][0] - path[idx - 1][0], path[idx][1] - path[idx - 1][1])
    return step_time(cabin, path[idx], path[idx + 1], heading, new_heading, params)

def simulate(cabin, paths, params, rng=None, step_cache=None):
    seats = sorted(paths, key=lambda s: paths[s][1])
    route = [paths[s][0] for s in seats]
    n     = len(seats)
    last  = [len(r) - 1 for r in route]

    if step_cache is None:
        steps = [[move_time(cabin, r, i, params) for i in range(len(r) - 1)] for r in route]
    else:
        steps = []
        for r in route:
            key = tuple(r)
            if key not in step_cache:
                step_cache[key] = [move_time(cabin, r, i, params) for i in range(len(r) - 1)]
            steps.append(step_cache[key])

    if rng is None:
        reaction = np.full(n, 0.5 * (params['reaction_min'] + params['reaction_max']))
        speed    = np.ones(n)
    else:
        sex, age, speed = sample_passengers(n, rng)
        reaction = reaction_times(sex, age, rng, params)
        # worst = speed.argmin()

    # plain lists: scalar access is several times faster than on numpy arrays
    speed      = list(speed)
    busy_until = list(reaction)
    waiting    = busy_until[:]
    pos        = [0] * n
    exit_time  = [np.nan] * n
    active     = [True] * n
    n_active   = n
    pass_time  = params['pass_time']

    occupant = {seat: k for k, seat in enumerate(seats)}
    ready    = {e: params['exit_ready'][exit_type(cabin, e, params)] for e in cabin['exits'].values()}
    occupant.update({e: -1 for e in ready})

    t = min(busy_until)
    while n_active:
        for e in [e for e, t_e in ready.items() if t_e <= t]:
            del occupant[e], ready[e]

        # idle passengers as a heap keyed (waiting, k): same order as the stable argsort before
        heap = [(waiting[k], k) for k in range(n) if active[k] and busy_until[k] <= t]
        heapify(heap)
        parked = {}          # cell -> passengers blocked on it; they only matter again once it is freed

        def free(cell):
            for q in parked.pop(cell, ()):
                heappush(heap, (waiting[q], q))

        while heap:
            _, k = heappop(heap)
            if not active[k] or busy_until[k] > t:      # already moved (e.g. rotated in a cycle)
                continue
            p   = pos[k]
            cur = route[k][p]

            # at the exit cell: leave the aircraft
            if p == last[k]:
                del occupant[cur]
                exit_time[k] = busy_until[k]
                active[k]    = False
                n_active    -= 1
                free(cur)
                continue

            nxt = route[k][p + 1]
            j   = occupant.get(nxt)

            # next cell free: move, then release the cell we left to the longest-waiting passenger wanting it
            if j is None:
                del occupant[cur]
                occupant[nxt] = k
                busy_until[k] = t + steps[k][p] / speed[k]
                waiting[k]    = busy_until[k]
                pos[k]        = p + 1
                free(cur)
                continue

            # blocked: check for a cycle (done for every blocked passenger, as before)
            cyc = find_cycle(k, pos, last, route, occupant, busy_until, t) if j >= 0 else None
            if cyc:
                for a in cyc:
                    occupant[route[a][pos[a] + 1]] = a
                for a in cyc:
                    busy_until[a] = t + steps[a][pos[a]] / speed[a] + pass_time
                    waiting[a]    = busy_until[a]
                    pos[a]       += 1
                continue

            # still blocked: park on the wanted cell instead of being rescanned after every move
            parked.setdefault(nxt, []).append(k)

        pending = [busy_until[k] for k in range(n) if active[k] and busy_until[k] > t] + list(ready.values())
        if pending:
            t = min(pending)
        elif n_active:
            stuck = [(seats[k], route[k][pos[k]]) for k in range(n) if active[k]]
            raise RuntimeError(f"deadlock at t = {t:.1f} s, (seat, position) of stuck passengers: {stuck}")

    return seats, np.array(exit_time)


def find_cycle(k, pos, last, route, occupant, busy_until, t):
    chain, a = [k], k
    while True:
        if pos[a] == last[a]:
            return None
        j = occupant.get(route[a][pos[a] + 1])
        if j is None or j < 0 or t < busy_until[j]:
            return None
        if j == k:
            return chain
        if j in chain:
            return None
        chain.append(j)
        a = j


# ----------------------------------------------------------------------------------------------------------------------
# Monte Carlo and scenarios
# ----------------------------------------------------------------------------------------------------------------------
def monte_carlo(cabin, params):
    """Run the evacuation n_runs times with random passengers; returns (seats, paths, exit times [n_runs, n_pax])."""
    rng   = np.random.default_rng(params['seed'])
    paths = assign_exits(cabin, params)
    runs  = [simulate(cabin, paths, params, rng) for _ in range(params['n_runs'])]
    return runs[0][0], paths, np.array([r[1] for r in runs])


def run_scenarios(cabin, scenarios, params):
    """Monte Carlo of each scenario {name: blocked exit names}; prints TET statistics and returns {name: monte_carlo output}."""
    results = {}
    # print(f"{'scenario':14s} {'mean':>6s} {'std':>5s} {'P5':>6s} {'P50':>6s} {'P95':>6s} {'max':>6s} {'<90 s':>6s}")
    print(f"{'scenario':14s} {'mean':>6s} {'P5-P95':>6s} {'max':>6s} {'<90 s':>6s}")

    for name, blocked in scenarios.items():
        results[name] = monte_carlo(block_exits(cabin, blocked), params)
        total = results[name][2].max(axis=1)  # TET of each run
        p5, p50, p95 = np.percentile(total, [5, 50, 95])
        # print(f"{name:14s} {total.mean():6.1f} {total.std():5.1f} {p5:6.1f} {p50:6.1f} {p95:6.1f} {total.max():6.1f} "
        #       f"{100 * (total <= CERT_LIMIT).mean():5.0f}%")


        print(f"{name:14s} {total.mean():6.1f} &{p5:6.1f}--{p95:6.1f}&{total.max():6.1f} "
              f"&{100 * (total <= CERT_LIMIT).mean():5.2f}\%")
    print()
    return results


def print_exit_usage(cabin, paths, seats, exit_time):
    """Print the passenger count and last-out time of each open exit."""
    for name, e in cabin['exits'].items():
        times = [exit_time[k] for k, s in enumerate(seats) if paths[s][0][-1] == e]
        last  = f"{max(times):6.1f} s" if times else "     -"
        print(f"  {name:7s}: {len(times):3d}  {last}")
    print()


def compare_routers(cabin, params):
    """Print routing compute time and nominal evacuation time for every routing method."""
    print(f"{'method':16s} {'routing [s]':>12s} {'evacuation [s]':>15s}")
    for name in ROUTERS:
        p      = dict(params, routing=name)
        t0     = time.perf_counter()
        paths  = assign_exits(cabin, p)
        t_rout = time.perf_counter() - t0
        _, exit_time = simulate(cabin, paths, p)
        print(f"{name:16s} {t_rout:12.2f} {exit_time.max():15.1f}")
    print()
