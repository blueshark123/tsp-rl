"""All real-world inputs and modeling assumptions for the E 116th St case study, in one place.

Every number is tagged:
  [DATA]   pulled from public data (source given)
  [DOT]    from NYC DOT's project materials
  [ASSUME] a modeling assumption -- check it and change it here if you find better information
  [CALIB]  set by calibrate.py so the simulated "before" bus speed matches MTA's observed speed

Corridor: E 116th St from Madison Ave to 1st Ave, the M116 timepoint segment in MTA's
Bus Route Segment Speeds data. The RL agent controls the Lexington Ave signal; the other five
signals run fixed-time.
"""

# ---------------------------------------------------------------- geometry
# Avenues from west to east: (name, x position along 116th St in m, traffic direction, lanes)
# Positions follow the Manhattan grid: short blocks Madison-Park-Lexington, long blocks east of Lex.
# [ASSUME] block lengths and avenue lane counts: verify on a map (Google Maps measure tool / OSM).
AVENUES = [
    ("Mad", 0,   "NB", 3),    # Madison Ave, one-way northbound
    ("Park", 125, "2W", 2),   # Park Ave, two-way (2 lanes each way); Metro-North viaduct overhead
    ("Lex", 250, "SB", 3),    # Lexington Ave, one-way southbound
    ("3rd", 440, "NB", 4),    # 3rd Ave, one-way northbound
    ("2nd", 640, "SB", 4),    # 2nd Ave, one-way southbound
    ("1st", 840, "NB", 4),    # 1st Ave, one-way northbound
]
WEST_STUB = 150      # m of 116th St modeled west of Madison
EAST_STUB = 150      # m east of 1st Ave
AVE_STUB = 150       # m of each avenue modeled north and south of 116th St
STREET_SPEED = 11.18 # 25 mph, NYC default speed limit [DATA: NYC law]
AVE_SPEED = 11.18
TURN_BAY = 40        # m, left-turn bay length in the after design [ASSUME]

# 116th St lanes per direction
# BEFORE [ASSUME]: two unmarked travel lanes per direction, curb lane often blocked by double parking
#   (DOT describes "lack of roadway organization" and a stop "blocked by parked car").
# AFTER [DOT, June 2026 CB11 deck]: "24/7 curbside and offset bus lanes" and
#   "a single general travel lane and left turn bays in each direction"; parking/loading moves
#   to the curb, outside the bus lane, so it no longer blocks moving traffic.
BEFORE_LANES = 2
# Left turns allowed from 116th St (to the avenue's direction of travel).
# [DOT] Left turns from 116th St onto Park Ave are restricted.
LEFT_ALLOWED = {
    "EB": {"Mad", "3rd", "1st"},   # eastbound turns left = north, onto northbound avenues
    "WB": {"Lex", "2nd"},          # westbound turns left = south, onto southbound avenues
}

# ---------------------------------------------------------------- signals
# [ASSUME] Manhattan-style fixed-time plan, 90 s cycle. NYC DOT does not publish timing plans:
#   time the Lexington signal in person and update these.
CYCLE = {"ave_green": 50, "street_green": 30, "yellow": 3, "all_red": 2}
OFFSETS = {"Mad": 0, "Park": 0, "Lex": 0, "3rd": 0, "2nd": 0, "1st": 0}   # [ASSUME]
QUEUE_JUMP = 7        # s of bus-only green before 116th St traffic at Lexington [ASSUME length; DOT confirms a queue jump]

# ---------------------------------------------------------------- buses
# M116 [DATA: MTA Bus Route Segment Speeds 2025, hour 16 (4-5 pm)]
#   eastbound trips at hour 16 summed over 2025 = 2653  -> ~7.3 per hour (all days)
#   westbound = 2545 -> ~7.0 per hour. Weekdays run a little more often: use 8/h.
M116_PER_HOUR = 8
# [DATA: MTA Bus Hourly Ridership, Oct 2025, 4-5 pm] 10,850 boardings / 30 days = ~362 per hour,
#   over ~15 trips/h in both directions = ~25 boardings per trip.
# [ASSUME] riders on board in this segment ~ boardings per trip, spread uniformly 10-40.
M116_RIDERS = (10, 40)
# Lexington Ave buses crossing 116th St southbound [DATA: segment speeds 2025, hour 16]
#   M101 2259 + M103 1311 + M102 1392 trips/year -> ~13.6 per hour
LEX_BUS_PER_HOUR = 14
LEX_BUS_RIDERS = (15, 50)  # [ASSUME]
DWELL = (12, 35)           # s per stop, uniform [ASSUME]
# M116 stops between Madison and 1st Ave: near-side before these avenues [ASSUME locations]
M116_STOPS = {"EB": ["Park", "Lex", "3rd", "2nd"], "WB": ["2nd", "Lex", "Park", "Mad"]}
LATENESS_MEAN, LATENESS_SD = 60.0, 90.0   # [ASSUME] same as the synthetic study

# ---------------------------------------------------------------- cars (veh/h)
# [ASSUME] base volumes; 116th St volumes are scaled by STREET_SCALE [CALIB].
STREET_VPH = {"EB": 350, "WB": 350}
AVE_VPH = {"Mad": 900, "Park_NB": 400, "Park_SB": 400, "Lex": 900, "3rd": 1300, "2nd": 1300, "1st": 1200}
TURN_SHARE = 0.06          # share of 116th St traffic turning at each allowed avenue [ASSUME]
AVE_TURN_SHARE = 0.05      # share of avenue traffic turning onto 116th St, each allowed side [ASSUME]
CAR_OCCUPANCY = 1.3

# Double parking in the before condition: delivery/pick-up vehicles stopping in the curb travel lane.
# [CALIB] stops per hour per block per direction; durations [ASSUME].
BLOCKER_DURATION = (60, 300)

# Calibrated values: calibrate.py writes nyc116/calibrated.json, loaded here if present.
STREET_SCALE = 1.0
BLOCKERS_PER_HOUR = {"EB": 4.0, "WB": 4.0}   # stops per hour per block, by direction
import json as _json, os as _os  # noqa: E401,E402
_cal = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "calibrated.json")
if _os.path.exists(_cal):
    with open(_cal) as _f:
        _c = _json.load(_f)
    STREET_SCALE, BLOCKERS_PER_HOUR = _c["street_scale"], _c["blockers_per_hour"]

# ---------------------------------------------------------------- pedestrians at Lexington
# [DATA: MTA Subway Hourly Ridership] 116 St (6) station: 921 entries, Wed Oct 15 2025, 4-5 pm.
# [ASSUME] street crossings at the intersection ~ entries x 1.0 (exits + through walkers - non-crossers),
#   split evenly over the four crosswalks.
STATION_ENTRIES = 921
PED_CROSSINGS_PER_HOUR = STATION_ENTRIES * 1.0

# ---------------------------------------------------------------- calibration targets
# [DATA: MTA Bus Route Segment Speeds 2025, hour 16, all days]
TARGET_MPH = {"EB": 3.87, "WB": 4.47}   # EB: Madison -> 1st Ave (0.565 mi); WB: Pleasant -> Madison (0.697 mi)
