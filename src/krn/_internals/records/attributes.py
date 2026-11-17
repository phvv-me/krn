"""The attributes a delivered kernel failure carries, so krn.debug reads its source back without parsing its notes."""

RAISED = "__krn_raised__"  # a rebuilt error's Raised: its raise site, its lane and its logical item
LAUNCH = "__krn_launch__"  # a delivered failure's LaunchOrigin: the launch line and the target's name
