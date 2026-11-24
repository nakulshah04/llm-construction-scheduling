#!/bin/bash
# On PACE, after staging: clone or update $PROJ/repo from the bundle at exactly the staged commit, link the data.
set -euo pipefail
PROJ=${PROJ:-$HOME/scratch/projects/CS7650-Scheduling}
BUNDLE=$PROJ/pace-b/b.bundle
BRANCH=$(cat $PROJ/pace-b/BRANCH)
want=$(cat $PROJ/pace-b/COMMIT)
if [ ! -d $PROJ/repo/.git ]; then
  git clone -q -b $BRANCH $BUNDLE $PROJ/repo
else
  git -C $PROJ/repo fetch -q $BUNDLE "refs/heads/$BRANCH"
  git -C $PROJ/repo checkout -q -f -B $BRANCH FETCH_HEAD
fi
got=$(git -C $PROJ/repo rev-parse HEAD)
[ "$got" = "$want" ] || { echo "FAIL: repo at $got, staged $want"; exit 1; }
mkdir -p $PROJ/repo/data/raw
ln -sfn $PROJ/data/raw/collected-input $PROJ/repo/data/raw/collected-input
if [ -n "$(git -C $PROJ/repo status --porcelain)" ]; then
  echo "FAIL: repo has local changes"; git -C $PROJ/repo status --short; exit 1
fi
echo "staged: repo at ${got:0:7} ($BRANCH), clean, data linked"
