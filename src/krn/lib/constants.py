# A body that holds the device past this a call ends the first call's contest: a later one runs three times before it
# loses (`FAR`), so a hundred times slower it holds the device 6 s, inside kbench's 10 s first call.
CONTEST_MILLISECONDS = 20.0
FAR = 2.0  # a body this many times slower than the fastest before it, past `CONTEST_MILLISECONDS`, is timed no further
MILLISECONDS_PER_SECOND = 1000
