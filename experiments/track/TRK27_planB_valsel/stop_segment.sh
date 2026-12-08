#!/bin/bash
# Stop a running Phase B segment cleanly (e.g. at the end of a time slot): kills the segment's whole process group (the segment
# script, its training run and its background grids). Relaunching the same segment later resumes from the last finished epoch.
pid=$(pgrep -f "run_step30_seg[123].sh" | head -1)
[ -z "$pid" ] && { echo "no Phase B segment is running"; exit 0; }
pgid=$(ps -o pgid= -p $pid | tr -d ' ')
echo "$(date -Is) stopping $(ps -o args= -p $pid) (process group $pgid)" | tee -a "$(dirname "$0")/status.log"
kill -TERM -- -$pgid
