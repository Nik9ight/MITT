#!/bin/bash
# Shared helpers for the Phase B segment scripts (RESEARCH_LOG step 30). Sourced, not run. VAL ONLY: nothing here reads test.
# Every step is idempotent: finished training runs (done.json), complete caches (VID30.npz), finished evaluations and decisions
# are skipped, and an interrupted training run resumes from its last checkpoint. So a segment can simply be launched again
# after an interruption (end of a time slot, reboot, crash).
P=/home/imran/anaconda3/envs/surgitrack/bin/python
W=/home/imran/Desktop/Surgi_Track/work
cd $W || exit 1
E=TRK27_planB_valsel
D=experiments/track/$E
mkdir -p $D/logs
# One segment at a time: a second launch (e.g. the command run twice) would train into the same folders and corrupt them
# (it happened on 2026-11-23). The lock is held by this shell and its children and released automatically when they exit.
exec 9> $D/.segment.lock
if ! flock -n 9; then
  echo "$(date -Is) [$SEG] REFUSED: another Phase B segment is already running (lock $D/.segment.lock); not starting a second copy" \
    | tee -a $D/status.log
  exit 1
fi
# DIR02's recipe (experiments/dir/DIR02_fsl_pad050_letterbox_wcbal/config.json) and DET07's (its args.yaml)
DIR_RECIPE="--pad 0.5 --resize letterbox --batch 32 --epochs 132 --patience 20 --lr 3e-4 --balance within_class --weight-cap 10.0"
DET_RECIPE="--model $W/external/pretrained/yolo11l.pt --epochs 60 --imgsz 640 --batch 16 --patience 15"

say() { echo "$(date -Is) [$SEG] $*" | tee -a $D/status.log; }
fail() { say "STOPPED: $*"; exit 1; }
planb() {  # plan_phaseB.py with TrackEval's chatter filtered; keeps the exit code
  $P scripts/plan_phaseB.py "$@" 2>&1 | grep -v -e BURST -e "^[[:space:]]*$" -e "Config:" -e THRESHOLD -e PRINT_CONFIG -e "^Evaluating"
  return ${PIPESTATUS[0]}
}
short() { echo "${1%%_*}"; }  # DIR06_b2-... -> DIR06

segment_start() {
  say "===== segment start; GPU: $(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader)"
  SNAP=data_prep/verification/snapshots/dataset_before_trk27_$SEG.tsv
  [ -f $SNAP ] || $P scripts/dataset_snapshot.py $SNAP > $D/logs/snapshot_before_$SEG.log 2>&1
  [ -f $D/decisions/stack.json ] || planb init || fail "stack init"
  T_SEG=$(date +%s)
}

segment_end() {
  $P scripts/dataset_snapshot.py $D/logs/snapshot_after_$SEG.tsv > /dev/null 2>&1
  local cmp; cmp=$($P scripts/dataset_snapshot.py $SNAP $D/logs/snapshot_after_$SEG.tsv 2>&1 | tail -1)
  say "===== segment done in $(( ($(date +%s) - T_SEG) / 60 )) min this launch; dataset check: $cmp"
}

train_dir() {  # train_dir NAME [extra train_direction.py args]
  local n=$1; shift
  if [ -f experiments/dir/$n/done.json ]; then say "$n: already done"; return 0; fi
  local r=""
  if [ -f experiments/dir/$n/ckpt.pt ]; then r="--resume"; say "$n: resuming from its last epoch"; fi
  say "$n: training ($*)"
  $P scripts/train_direction.py --name $n $DIR_RECIPE "$@" $r >> $D/logs/$n.stdout.log 2>&1
  local rc=$?
  [ $rc -eq 3 ] && { say "$n: CUDA OUT OF MEMORY. Stopped; nothing was changed. Ask before changing any setting."; exit 3; }
  [ $rc -ne 0 ] && fail "$n: training exit $rc (see $D/logs/$n.stdout.log)"
  say "$n: done — $(tail -1 experiments/dir/$n/train.log)"
}

train_det() {  # train_det NAME [extra train_det.py args]
  local n=$1; shift
  if [ -f experiments/det/$n/done.json ]; then say "$n: already done"; return 0; fi
  local r=""
  if [ -f experiments/det/$n/weights/last.pt ]; then r="--resume"; say "$n: resuming from weights/last.pt"; fi
  say "$n: training ($*)"
  $P scripts/train_det.py --name $n $DET_RECIPE "$@" $r >> $D/logs/$n.stdout.log 2>&1
  local rc=$?
  [ $rc -eq 3 ] && { say "$n: CUDA OUT OF MEMORY. Stopped; nothing was changed. Ask before changing any setting."; exit 3; }
  [ $rc -ne 0 ] && fail "$n: training exit $rc (see $D/logs/$n.stdout.log)"
  say "$n: done — $(cat experiments/det/$n/done.json | tr -d '\n ' | cut -c1-160)"
}

make_cache() {  # make_cache OUT DET DIR   (val, 1 fps, NMS 0.3, as CACHE18)
  local out=$1 det=$2 dir=$3 c=experiments/cache/$1
  if [ -f $c/VID30.npz ]; then say "$out: exists"; return 0; fi
  if ls $c/*.npz > /dev/null 2>&1; then mv $c ${c}_partial_$(date +%s); say "$out: an interrupted partial cache was set aside"; fi
  say "$out: building"
  $P scripts/cache_val.py --det $det --est $dir --out $out --iou 0.3 >> $D/logs/caches.log 2>&1 || fail "cache $out failed"
}

has_grid() { [ -f $D/eval/$1.json ] && grep -q '"gridmax"' $D/eval/$1.json; }

eval_quick() {  # eval_quick TAG CACHE   (tracking at the stack's params + subsets + detector AP; seconds)
  [ -f $D/eval/$1.json ] && { say "eval $1: exists"; return 0; }
  planb eval --tag $1 --val-cache $2 >> $D/logs/eval_$1.log || fail "eval $1"
  say "eval $1: $(tail -1 $D/logs/eval_$1.log)"
}

eval_grid_bg() {  # eval_grid_bg TAG CACHE   (adds the 486-config grid; CPU, ~25 min; runs in the background)
  if has_grid $1; then say "eval+grid $1: exists"; return 0; fi
  say "eval+grid $1: started in the background"
  nice -n 10 $P scripts/plan_phaseB.py eval --tag $1 --val-cache $2 --grid > $D/logs/eval_$1.log 2>&1 &
  BG+=($!)
}

wait_bg() {
  local ok=0
  for pid in "${BG[@]}"; do wait $pid || ok=1; done
  BG=()
  [ $ok -eq 0 ] || fail "a background evaluation failed (see $D/logs/eval_*.log)"
  say "background evaluations finished"
}

decide() {  # decide ID TAGS... [-- RUNS...]
  local id=$1; shift
  [ -f $D/decisions/$id.json ] && { say "decision $id: exists"; return 0; }
  planb decide --id $id "$@" >> $D/logs/decide_$id.log || fail "decision $id"
  say "decision $id: $(tail -1 $D/logs/decide_$id.log)"
}
BG=()
