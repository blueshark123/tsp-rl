"""Rule-based controllers. Each is a callable policy(env, obs) -> action (0 main green, 1 cross green).

SUMO's built-in actuated control is the other baseline: run TSPEnv(tls="actuated"); it ignores actions.
"""


class FixedTime:
    """Pre-timed plan: main street `g_main` s, cross street `g_cross` s (plus yellow + all-red)."""

    def __init__(self, g_main=40, g_cross=25):
        self.split = (g_main, g_cross)

    def __call__(self, env, obs):
        if env.time_in_phase < self.split[env.phase]:
            return env.phase
        return 1 - env.phase


class RuleTSP(FixedTime):
    """Fixed-time plan plus classic transit signal priority.

    - green extension: main street green is held up to `max_ext` s past its split while a bus approaches
    - early green: cross-street green is cut short (after min green) when a bus approaches
    conditional=True only grants priority to buses more than `late_threshold` s behind schedule.
    """

    def __init__(self, g_main=40, g_cross=25, max_ext=10, detect=150.0,
                 conditional=False, late_threshold=60.0):
        super().__init__(g_main, g_cross)
        self.max_ext, self.detect = max_ext, detect
        self.conditional, self.late_threshold = conditional, late_threshold

    def __call__(self, env, obs):
        buses = env.bus_requests(self.detect)
        if self.conditional:
            buses = [b for b in buses if b[3] > self.late_threshold]
        if buses:
            if env.phase == 0 and env.time_in_phase < self.split[0] + self.max_ext:
                return 0                         # extend main-street green
            if env.phase == 1 and env.time_in_phase >= env.min_green:
                return 0                         # early return to main-street green
        return super().__call__(env, obs)


def make_policy(name):
    return {
        "fixed": FixedTime(),
        "tsp_always": RuleTSP(conditional=False),
        "tsp_conditional": RuleTSP(conditional=True),
    }[name]
