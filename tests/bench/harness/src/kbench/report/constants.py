"""The constants more than one report module reads."""

# Mojo and Julia's own host time per call, read over the child's pipe: shown on the pages, never ranked there; their
# steady batches rank in the BEST leaderboard, timed as the host's are
CHILD_CLOCK = "child"
HDI = 0.95  # the probability mass of every highest density interval a report states
HOST_CLOCK = "host"  # the host wall time of one synchronized call: the only clock a page ranks a row on
NS_PER_MS = 1e6
