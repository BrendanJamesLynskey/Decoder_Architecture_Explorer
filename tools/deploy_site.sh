#!/bin/bash
# Deploy site/public to production on Vercel (project decoder-explorer, https://decoder-explorer.vercel.app).
# Owner-run. Checks first: the site must be up to date and pass build.py --check (numbers, facts, evidence, wording).
#   tools/deploy_site.sh
set -euo pipefail
cd "$(dirname "$0")/.."
git pull --ff-only -q
python3 site/build.py --check
export VERCEL_ORG_ID=team_3UQTlUTrPxCRz2wHLTRhIQaU VERCEL_PROJECT_ID=prj_zHfiPYokpAJSURmeVmbMrbnePwNf
vercel deploy site/public --prod --yes
echo "Live: https://decoder-explorer.vercel.app (commit $(git rev-parse --short HEAD))"
