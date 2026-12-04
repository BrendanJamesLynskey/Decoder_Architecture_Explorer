#!/bin/bash
# Deploy site/public to production on Vercel (Inference Architecture Lab, https://inference-architecture-lab.vercel.app;
# the old address https://decoder-explorer.vercel.app redirects to it).
# Owner-run. Checks first: the site must be up to date and pass build.py --check (numbers, facts, links, evidence, wording).
#   tools/deploy_site.sh
set -euo pipefail
cd "$(dirname "$0")/.."
git pull --ff-only -q
python3 site/build.py --check
export VERCEL_ORG_ID=team_3UQTlUTrPxCRz2wHLTRhIQaU VERCEL_PROJECT_ID=prj_zHfiPYokpAJSURmeVmbMrbnePwNf
vercel deploy site/public --prod --yes
echo "Live: https://inference-architecture-lab.vercel.app (commit $(git rev-parse --short HEAD))"
