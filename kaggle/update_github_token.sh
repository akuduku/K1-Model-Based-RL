#!/bin/bash
# Replace only the GitHub token in the private Kaggle dataset <user>/k1-secrets; the W&B key stays as it is.
#   bash kaggle/update_github_token.sh      (in a terminal: it asks for the token, input hidden)
# The token: GitHub -> Settings -> Developer settings -> Fine-grained tokens, Contents read-only on the private
# repos the kernels clone (akuduku/k1-sprint, akuduku/k1-rl-core).  The script checks it can read them before it
# uploads.  Nothing is written outside a private temporary folder, which is deleted at the end.
set -euo pipefail
KAGGLE=${KAGGLE:-kaggle}
KAGGLE_USER=${KAGGLE_USER:-$("$KAGGLE" config view | sed -n 's/^- username: //p')}
DATASET="$KAGGLE_USER/k1-secrets"
REPOS=${REPOS:-"akuduku/k1-sprint akuduku/k1-rl-core"}
[ -t 0 ] || { echo "run this in a terminal: it reads the token from the keyboard" >&2; exit 1; }

read -rsp "New GitHub token (github_pat_..., read-only on $REPOS): " GITHUB_TOKEN; echo
[ -n "$GITHUB_TOKEN" ] || { echo "no token given" >&2; exit 1; }
for repo in $REPOS; do
    code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $GITHUB_TOKEN" "https://api.github.com/repos/$repo")
    echo "$repo: HTTP $code"
    [ "$code" = 200 ] || { echo "the token cannot read $repo: nothing uploaded" >&2; exit 1; }
done

umask 077
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
"$KAGGLE" datasets download "$DATASET" -p "$STAGE/old" --unzip -q > /dev/null
GITHUB_TOKEN="$GITHUB_TOKEN" python3 - "$STAGE" "$DATASET" <<'PY'
import json, os, sys
from pathlib import Path
stage, dataset = Path(sys.argv[1]), sys.argv[2]
old = json.loads(next((stage / "old").rglob("k1_secrets.json")).read_text())
if not old.get("WANDB_API_KEY"):
    sys.exit("the dataset has no WANDB_API_KEY: use upload_secrets.sh instead")
(stage / "new").mkdir()
(stage / "new" / "k1_secrets.json").write_text(json.dumps({"GITHUB_TOKEN": os.environ["GITHUB_TOKEN"],
                                                          "WANDB_API_KEY": old["WANDB_API_KEY"]}))
(stage / "new" / "dataset-metadata.json").write_text(json.dumps({"title": "k1-secrets", "id": dataset,
                                                                 "licenses": [{"name": "other"}]}))
PY
"$KAGGLE" datasets version -p "$STAGE/new" -m "github token $(date +%F)" -q
echo "waiting until Kaggle has processed it ..."
for _ in $(seq 1 30); do
    case "$("$KAGGLE" datasets status "$DATASET" 2>&1)" in *ready*) break ;; esac
    sleep 10
done
echo "new version of $DATASET uploaded; the local copy is deleted"
