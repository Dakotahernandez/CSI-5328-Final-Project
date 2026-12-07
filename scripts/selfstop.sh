#!/usr/bin/env bash
# Let a Runpod pod stop itself with the pod's own API key (2026-12-03).
# The key is read inside the pod from the container's startup environment
# (/proc/1/environ). It is never printed, logged or copied anywhere.
#   bash /root/selfstop.sh --dry-run   check the key exists and runpodctl can read this pod
#   bash /root/selfstop.sh --arm       start the two safety caps (nohup; survive lost ssh)
#   bash /root/selfstop.sh stop        stop this pod now
set -euo pipefail
mode=${1:-stop}
DONE_FLAG=/workspace/project/logs/RUNS_DONE
read_env() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p" | head -1; }
RUNPOD_API_KEY=$(read_env RUNPOD_API_KEY)
POD_ID=$(read_env RUNPOD_POD_ID)
export RUNPOD_API_KEY
if [ -z "$RUNPOD_API_KEY" ] || [ -z "$POD_ID" ]; then
  echo "selfstop: key or pod id missing"; exit 1
fi
case "$mode" in
  --dry-run)
    echo "selfstop: key present; pod id $POD_ID"
    runpodctl get pod "$POD_ID" 2>&1 | head -3
    ;;
  --arm)
    # Hard cap: stop 100 minutes from now, whatever happens.
    nohup bash -c "sleep 6000; bash /root/selfstop.sh stop" > /root/selfstop-hard.log 2>&1 < /dev/null &
    # Soft cap: stop 20 minutes after the runs finish, even if nothing was copied back.
    nohup bash -c "until [ -f $DONE_FLAG ]; do sleep 30; done; sleep 1200; bash /root/selfstop.sh stop" \
      > /root/selfstop-after.log 2>&1 < /dev/null &
    echo "selfstop: armed (hard stop in 100 min; stop 20 min after $DONE_FLAG)"
    ;;
  stop)
    echo "selfstop: stopping pod $POD_ID at $(date -u)"
    runpodctl stop pod "$POD_ID"
    ;;
  *) echo "usage: selfstop.sh --dry-run | --arm | stop"; exit 2 ;;
esac
