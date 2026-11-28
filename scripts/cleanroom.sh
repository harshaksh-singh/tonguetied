#!/bin/sh
# Fails if any tracked or untracked (not ignored) file, or any commit message, matches the private denylist (kept
# outside the repo). It prints only where a match is (file:line, or the denylist line number), never the text.
DENY="${CLEANROOM_DENYLIST:-$(cd "$(dirname "$0")/../.." && pwd)/.private/denylist.txt}"
[ -f "$DENY" ] || { echo "cleanroom: no denylist at $DENY (skipped)"; exit 0; }
status=0
n=0
while IFS= read -r pat; do
  n=$((n + 1))
  case "$pat" in ''|\#*) continue ;; esac
  # -c tracked, -o untracked, minus .gitignore'd: new files are checked before they are staged
  hits=$(git ls-files -z -co --exclude-standard | xargs -0 grep -nIiE "\b($pat)\b" -- 2>/dev/null \
    | cut -d: -f1,2 | grep -v '^scripts/cleanroom.sh:')
  if [ -n "$hits" ]; then echo "$hits" | sed "s/\$/: matches denylist line $n/"; status=1; fi
  if git log --format=%B 2>/dev/null | grep -qiE "\b($pat)\b"; then
    echo "cleanroom: a commit message matches denylist line $n"; status=1
  fi
done < "$DENY"
[ $status -eq 0 ] && echo "cleanroom: ok" || echo "cleanroom: FAILED"
exit $status
