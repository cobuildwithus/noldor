#!/usr/bin/env bash
# Zero-downtime / gradual canary rollout helper for westmarch-verifier-asg.
#
# Usage:
#   scripts/deploy-verifier.sh <launch-template-version> [--canary] [--delay-secs 300]
#
# How zero-downtime works:
#   1. MinHealthyPercentage=100, MaxHealthyPercentage=150 boots new instances BEFORE draining old ones.
#   2. Old instances enter Terminating:Wait (ASG hook `westmarch-verifier-graceful-drain`), immediately
#      deregister from both NLB target groups and return 503 on /healthz while keeping all existing
#      :9444 TCP sessions alive (`connection_termination.enabled=false`).
#   3. `westmarch-verifier-drain.service` waits until active :9444 connections hit 0 (up to 55 min
#      with 4m lifecycle heartbeats) before calling CompleteLifecycleAction(CONTINUE).
#   4. With `--canary`, AWS rolls in staged checkpoints ([50, 100] on 2 nodes or [25, 50, 100] on 4+)
#      with a bake window between batches so you can verify health before rolling the rest.
# Emergency escape hatch (bypass graceful drain immediately):
#   aws autoscaling delete-lifecycle-hook \
#     --lifecycle-hook-name westmarch-verifier-graceful-drain \
#     --auto-scaling-group-name westmarch-verifier-asg --region us-east-1
#
# Safety invariants (cannot brick upgrades):
#   - MinHealthyPercentage=100 + AutoRollback=true: broken LT versions never replace healthy nodes.
#   - Lifecycle hook uses DefaultResult=CONTINUE + HeartbeatTimeout=600s: if the drain watcher ever
#     crashes, AWS automatically proceeds after 10m; hard cap is 30-55m even if a zombie TCP client
#     holds :9444 open.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <launch-template-version> [--canary] [--delay-secs N]" >&2
  exit 2
fi

LT_VERSION="$1"
shift
CANARY=false
CHECKPOINT_DELAY=300
REGION="${AWS_REGION:-us-east-1}"
ASG_NAME="${WESTMARCH_VERIFIER_ASG:-westmarch-verifier-asg}"
LT_NAME="${WESTMARCH_VERIFIER_LT:-westmarch-verifier-lt}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --canary) CANARY=true; shift ;;
    --delay-secs) CHECKPOINT_DELAY="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

DESIRED=$(aws autoscaling describe-auto-scaling-groups \
  --auto-scaling-group-names "$ASG_NAME" \
  --region "$REGION" \
  --query 'AutoScalingGroups[0].DesiredCapacity' \
  --output text)

aws ec2 modify-launch-template \
  --launch-template-name "$LT_NAME" \
  --default-version "$LT_VERSION" \
  --region "$REGION" >/dev/null

aws autoscaling update-auto-scaling-group \
  --auto-scaling-group-name "$ASG_NAME" \
  --launch-template "LaunchTemplateName=${LT_NAME},Version=${LT_VERSION}" \
  --region "$REGION"

if [[ "$CANARY" == "true" ]]; then
  if [[ "$DESIRED" -ge 4 ]]; then
    CHECKPOINTS="[25, 50, 100]"
  else
    CHECKPOINTS="[50, 100]"
  fi
  PREFS=$(cat <<JSON
{"MinHealthyPercentage": 100, "MaxHealthyPercentage": 150, "InstanceWarmup": 60, "SkipMatching": true, "AutoRollback": true, "CheckpointPercentages": ${CHECKPOINTS}, "CheckpointDelay": ${CHECKPOINT_DELAY}}
JSON
)
else
  PREFS='{"MinHealthyPercentage": 100, "MaxHealthyPercentage": 150, "InstanceWarmup": 60, "SkipMatching": true, "AutoRollback": true}'
fi

echo "Starting zero-downtime rollout of ${LT_NAME} v${LT_VERSION} on ${ASG_NAME} (desired=${DESIRED}, canary=${CANARY})..."
aws autoscaling start-instance-refresh \
  --auto-scaling-group-name "$ASG_NAME" \
  --region "$REGION" \
  --strategy Rolling \
  --desired-configuration "{\"LaunchTemplate\":{\"LaunchTemplateName\":\"${LT_NAME}\",\"Version\":\"${LT_VERSION}\"}}" \
  --preferences "$PREFS"
