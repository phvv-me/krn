#!/bin/sh
# sync_to.sh <host> <dir>: a frozen copy of the nv-narrow worktree at <host>:<dir>/
rsync -a --delete --exclude __pycache__ --exclude /tmp --exclude .git --exclude evidence --exclude .mb --exclude roadmap --exclude docs /Users/pedro/Developer/projects/krn/krn-nv-narrow/ "$1":"$2"/
