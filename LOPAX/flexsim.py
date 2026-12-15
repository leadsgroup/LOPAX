import numpy as np
import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Geometry.LOPA.compute_layout_of_passenger_accommodations import compute_layout_of_passenger_accommodations
from LOPAX.cabin_grid import block_exits, lopa_to_cabin
from LOPAX.simulation import assign_exits, simulate

# ----------------------------------------------------------------------------------------------------------------------
# Calibration case: FAA CAMI Flexible Aircraft Cabin Simulator trials, control section (DOT/FAA/AM-21/01, pp. 11-12 and 36-40)
# ----------------------------------------------------------------------------------------------------------------------

FLEXSIM = {
    'rows'      : 11,      # [-] seat rows, 3-3 single aisle
    'pitch'     : 32,      # [in] seat pitch
    'seat_width': 18,      # [in] seat width
    'passengers': 60,      # [-] participants per trial, all exiting through door R1 onto a ramp
    'time_54'   : 36.66,   # [s] mean time for the first 54 out, 32/18 condition (Tables 25-26, 12 trials)
    'headway'   : 0.60,    # [s] mean individual egress time, 32/18 condition (Tables 27-29)
    'first_out' : 3.70,    # [s] mean first-out time, all trials (p. 39)
}


def flexsim_cabin(empty_row, params):
    """Cabin grid of the FlexSim control section with one seat row left empty and only door R1 open."""
    # build the test section through RCAIDE: one economy class, door at the front
    fuselage = RCAIDE.Library.Components.Fuselages.Fuselage()
    cabin    = RCAIDE.Library.Components.Fuselages.Cabins.Cabin()
    economy  = RCAIDE.Library.Components.Fuselages.Cabins.Classes.Economy()
    economy.number_of_seats_abrest          = 6
    economy.number_of_rows                  = FLEXSIM['rows']
    economy.seat_pitch                      = FLEXSIM['pitch'] * Units.inches
    economy.seat_width                      = FLEXSIM['seat_width'] * Units.inches
    door                    = RCAIDE.Library.Components.Fuselages.Cabins.Exits.Type_A()
    door.tag                = 'front_exit'
    door.percent_x_location = 0.0
    economy.append_exit(door)
    cabin.append_cabin_class(economy)
    fuselage.append_cabin(cabin)
    compute_layout_of_passenger_accommodations(fuselage)

    # door R1 only, and 60 of the 66 seats occupied
    layout = block_exits(lopa_to_cabin(fuselage, params), ['front_exit_L'])
    grid   = layout['grid'].copy()
    grid[empty_row][grid[empty_row] == 'S'] = 's'
    return dict(layout, grid=grid)


def flexsim_metrics(params, n_runs):
    """Simulated (time for first 54 out, mean interval at the door, first out) [s], averaged over runs and both empty-row cases."""
    # the trials used a ramp at an open door: no slide headway and no opening time
    p   = dict(params, exit_headway={**params['exit_headway'], 'floor_level': 0.0, 'dual_lane': 0.0},
               exit_ready={**params['exit_ready'], 'floor_level': 0.0, 'dual_lane': 0.0})
    out = []
    for empty_row in (1, FLEXSIM['rows']):  # which 6 of the 66 seats were empty is not reported; bracket front and back
        cabin = flexsim_cabin(empty_row, p)
        paths = assign_exits(cabin, p)
        rng   = np.random.default_rng(p['seed'])
        for _ in range(n_runs):
            t = np.sort(simulate(cabin, paths, p, rng)[1])
            out.append((t[53], np.mean(np.diff(t[:54])), t[0]))
    return np.mean(out, axis=0)


def validate_flexsim(params):
    """Print the simulated FlexSim evacuation against the measured trials; returns the simulated values."""
    sim = flexsim_metrics(params, params['n_runs'])
    print(f"FlexSim calibration check (DOT/FAA/AM-21/01)   measured   simulated")
    for name, key, value in zip(['time for first 54 out [s]', 'mean individual egress [s]', 'first out [s]'], ['time_54', 'headway', 'first_out'], sim):
        print(f"  {name:44s} {FLEXSIM[key]:8.2f} {value:11.2f}")
    print()
    return sim
