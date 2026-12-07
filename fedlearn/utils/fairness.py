"""Support-aware binary DP and EO from observed evaluation counts."""

import math
from itertools import product


GROUPS = (0, 1)
CELLS = tuple(product(GROUPS, repeat=2))
COUNT_KEYS = tuple((a,) for a in GROUPS) + CELLS


def binary_fairness(positive, support):
    """Compare the two groups only where both have samples."""
    def gap(keys):
        if any(support[key] == 0 for key in keys):
            return math.nan
        return abs(positive[keys[0]] / support[keys[0]] -
                   positive[keys[1]] / support[keys[1]])

    dp = gap(((0,), (1,)))
    eo = finite_max(gap(((0, y), (1, y))) for y in GROUPS)
    return {'DP': dp, 'EO': eo}


def pool_fairness(client_info):
    """Pool counts before comparing groups, even for locally undefined gaps."""
    positive = dict.fromkeys(COUNT_KEYS, 0)
    support = dict.fromkeys(COUNT_KEYS, 0)
    for info in client_info:
        for key in COUNT_KEYS:
            positive[key] += info['positive'][key]
            support[key] += info['support'][key]
    return binary_fairness(positive, support)


def finite_mean(values):
    valid = [value for value in values if math.isfinite(value)]
    return sum(valid) / len(valid) if valid else math.nan


def finite_max(values):
    return max((value for value in values if math.isfinite(value)), default=math.nan)
