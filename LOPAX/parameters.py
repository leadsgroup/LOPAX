import numpy as np
from collections import Counter
import math
from scipy.stats import truncnorm



# Walking speed by age decade and sex: mean [m/s] and standard deviation [m/s]
# Source table (mean (SD)):
#   Age   Male               Female
#   20s   1.39 (0.153)       1.40 (0.175)
#   30s   1.45 (0.094)       1.41 (0.127)
#   40s   1.46 (0.164)       1.39 (0.158)
#   50s   1.39 (0.229)       1.39 (0.151)
#   60s   1.35 (0.205)       1.29 (0.213)
#   70s   1.33 (0.196)       1.27 (0.211)
# MALE_NORMAL_SPEED   = {"20s": 1.39,  "30s": 1.45,  "40s": 1.46,  "50s": 1.39,  "60s": 1.35,  "70s": 1.33}
# FEMALE_NORMAL_SPEED = {"20s": 1.40,  "30s": 1.41,  "40s": 1.39,  "50s": 1.39,  "60s": 1.29,  "70s": 1.27}
# MALE_SPEED_DEV      = {"20s": 0.153, "30s": 0.094, "40s": 0.164, "50s": 0.229, "60s": 0.205, "70s": 0.196}
# FEMALE_SPEED_DEV    = {"20s": 0.175, "30s": 0.127, "40s": 0.158, "50s": 0.151, "60s": 0.213, "70s": 0.211}


# Population groups – passengers	Walking speed on flat terrain (e.g. corridors)
# Minimum (m/s)	Maximum (m/s)
# Females younger than 30 years	0.93	1.55
# Females 30-50 years old	0.71	1.19
# Females older than 50 years	0.56	0.94
# Females older than 50, mobility impaired (1)	0.43	0.71
# Females older than 50, mobility impaired (2)	0.37	0.61
# Males younger than 30 years	1.11	1.85
# Males 30-50 years old	0.97	1.62
# Males older than 50 years	0.84	1.4
# Males older than 50, mobility impaired (1)	0.64	1.06
# Males older than 50, mobility impaired (2)	0.55	0.91
# https://www.imorules.com/GUID-CF490367-700A-42FD-A203-C0777F9B6C8B.html
# Statutory Documents - IMO Publications and Documents - Circulars - Maritime Safety Committee - MSC.1/Circular.1533 – Revised Guidelines on Evacuation Analysis for New and Existing Passenger Ships – (6 June 2016) - Annex 3 - Guidelines for an Advanced Evacuation Analysis of New and Existing Passenger Ships - Appendix 1 - Method to Determine the Travel Duration (T) by Simulation Tools for the Advanced Evacuation Analysis

MALE_NORMAL_SPEED = {
    "20s": 1.48,
    "30s": 1.48,
    "40s": 1.48,
    "50s": 1.12,
    "60s": 1.12,
    "70s": 1.12
}

FEMALE_NORMAL_SPEED = {
    "20s": 1.24,
    "30s": 0.95,
    "40s": 0.95,
    "50s": 0.75,
    "60s": 0.75,
    "70s": 0.75
}


MALE_SPEED_DEV = {
    "20s": 0.153,
    "30s": 0.094,
    "40s": 0.164,
    "50s": 0.229,
    "60s": 0.229,
    "70s": 0.229
}

FEMALE_SPEED_DEV = {
    "20s": 0.175,
    "30s": 0.127,
    "40s": 0.158,
    "50s": 0.151,
    "60s": 0.151,
    "70s": 0.151
}

# tian et al
# MALE_NORMAL_SPEED   = {"20s": 1.1,  "30s": 1.1,  "40s": 1.1,  "50s": .9,  "60s": .9,  "70s": .9}
# FEMALE_NORMAL_SPEED = {"20s": 1.05,  "30s": 1.05,  "40s": 1.05,  "50s": .7,  "60s": .7,  "70s": .7}
# MALE_SPEED_DEV      = {"20s": 0.1, "30s": 0.1, "40s": 0.1, "50s": 0.2, "60s": 0.2, "70s": 0.2}
# FEMALE_SPEED_DEV    = {"20s": 0.15, "30s": 0.15, "40s": 0.2, "50s": 0.2, "60s": 0.2, "70s": 0.2}

# REACTION_TIME = {
#     "M": {"18-50": (0.0, 5.0), "50-60": (4.0, 7.0)},
#     "F": {"18-50": (0.0, 6.0), "50-60": (5.0, 8.0)},
# }

AGE_BAND = {"20s": "18-50", "30s": "18-50", "40s": "18-50",
            "50s": "50-60", "60s": "50-60", "70s": "50-60"}

AGES = ["20s", "30s", "40s", "50s", "60s", "70s"]


pct_female    = 0.40   # female passengers
pct_female_50 = 0.15   # female passengers equal to or older than  their 50s
pct_50        = 0.35   # all passengers equal to or older than in their 50s

PARAMS = {
    'aisle_speed'  : 1.2,                     # [m/s] walking speed on aisle/floor (fitted to FlexSim trials, DOT/FAA/AM-21/01)
    'seat_speed'   : .8,                     # [m/s] lateral speed into/out of/through a seat row (fitted to FlexSim trials)
    'turn_time'    : 0.0,                     # [s] added per change of heading (no source: zero, absorbed by the calibrated speeds)
    'exit_headway' : {'floor_level': 60 / 70, 'dual_lane': 60 / 140, 'overwing': 1.6},  # [s] time between successive passengers through an exit (floor-level slide 70/min/lane, ETSO-C69c 4.10.1; Type III, DOT/FAA/AM-02/16)
    'exit_ready'   : {'floor_level': 19.5, 'dual_lane': 19.5, 'overwing': 5.6},  # [s] exit unusable until opened (floor-level: mean time to ready exits and slides in 136 full-scale demonstrations, TC AC 604-002 Iss. 02 3.1.1(3); Type III hatch, DOT/FAA/AM-02/16)
    'dual_lane_exits': ['Type_A'],            # [-] exit types with a dual-lane slide (assumption)
    'pass_time'    : 0.0,                     # [s] added when two passengers squeeze past each other head-on (no source: zero)
    'reaction_min' : 2.38,                     # [s] shortest passenger reaction time (uniform distribution)
    'reaction_max' : 5.72,                     # [s] longest passenger reaction time (fitted to FlexSim trials)
    'speed_std'    : 0.0,                     # [-] std of per-passenger speed factor (normal, mean 1, clipped to 0.5-1.5; no source: zero)
    'routing'      : 'astar',                 # 'astar', 'dijkstra' or 'value_iteration'
    'n_runs'       : 200,                     # [-] Monte Carlo runs per scenario
    'seed'         : 0,                       # [-] random seed
    'aisle_min_gap': 0.15,                    # [m] clear gap between LOPA objects treated as an aisle
    'cluster_tol'  : 0.05,                    # [m] LOPA positions closer than this share a grid row/column
}

CERT_LIMIT = 90.0  # [s] FAA 14 CFR 25.803 evacuation time limit


def sample_passengers(n, rng):
    young = [a for a in AGES if AGE_BAND[a] == "18-50"]   # 20s, 30s, 40s
    old   = [a for a in AGES if AGE_BAND[a] == "50-60"]   # 50s, 60s, 70s

    # Integer head counts; ceil so each rule is met or exceeded
    n_f_old   = math.ceil(pct_female_50 * n)
    n_f_total = math.ceil(pct_female * n)
    n_old     = math.ceil(pct_50 * n)

    n_f_young = n_f_total - n_f_old
    n_m_old   = n_old - n_f_old
    n_m_young = n - n_f_old - n_f_young - n_m_old
    assert min(n_f_young, n_m_old, n_m_young) >= 0

    def split(count, ages):
        base, rem = divmod(count, len(ages))
        c = {a: base for a in ages}
        for a in rng.choice(ages, size=rem, replace=False):
            c[a] += 1
        return c

    # Build the passenger list with exact group counts
    sex_list, age_list = [], []
    for s, ages, count in [("F", old,   n_f_old),
                           ("M", old,   n_m_old),
                           ("F", young, n_f_young),
                           ("M", young, n_m_young)]:
        for a, c in split(count, ages).items():
            sex_list += [s] * c
            age_list += [a] * c

    sex = np.array(sex_list)
    age = np.array(age_list)

    # Random speed per passenger from their group's normal distribution
    mu = np.array([(FEMALE_NORMAL_SPEED if s == "F" else MALE_NORMAL_SPEED)[a]
                   for s, a in zip(sex, age)])
    sd = np.array([(FEMALE_SPEED_DEV if s == "F" else MALE_SPEED_DEV)[a]
                   for s, a in zip(sex, age)])

    speeds = rng.uniform(mu - sd, mu + sd)

    return sex, age, speeds


def reaction_times(sex, age, rng, params=PARAMS):
    n = len(sex)
    lo = params['reaction_min']
    hi = params['reaction_max']
    return rng.uniform(lo,hi,size=n)

    center = 3.7
    half_range = min(center - lo, hi - center)
    return rng.uniform(center - half_range,center + half_range,size=n)

