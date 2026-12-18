#!/usr/bin/env bash
# One-time setup so GitHub Actions can deploy without a key (Workload Identity Federation). Run by hand once, by
# someone who can change the project's permissions, from the repository root:   bash deploy/setup_cd.sh
#
# What it makes:
# - a pool and a provider that accept a GitHub Actions token only when it comes from this repository (by its
#   number, which a rename does not change and nobody else can take) and from a push to main
# - the deployer account, which may push images to the agent repository, deploy the data-agent service and run it
#   as agent-runner. It cannot read secrets, create anything or change permissions.
# Safe to run again: each step looks first and only creates what is missing.
set -euo pipefail

PROJECT=sec-data-agent
REGION=us-central1
SERVICE=data-agent
REPO=agent
GITHUB_REPO_ID=1497872789  # gh api repos/uiyort/sec-data-agent --jq .id
POOL=github
PROVIDER=github-actions
DEPLOYER=deployer
DEPLOYER_SA="$DEPLOYER@$PROJECT.iam.gserviceaccount.com"
RUNNER_SA="agent-runner@$PROJECT.iam.gserviceaccount.com"
gc() { gcloud --project "$PROJECT" --quiet "$@"; }
step() { echo; echo "== $*"; }
NUMBER=$(gc projects describe "$PROJECT" --format='value(projectNumber)')

step "1. APIs the token exchange needs"
gc services enable iamcredentials.googleapis.com sts.googleapis.com

step "2. Pool and provider: only this repository, only main"
gc iam workload-identity-pools describe "$POOL" --location=global >/dev/null 2>&1 ||
  gc iam workload-identity-pools create "$POOL" --location=global --display-name="GitHub Actions"
gc iam workload-identity-pools providers describe "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" >/dev/null 2>&1 ||
  gc iam workload-identity-pools providers create-oidc "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository_id=assertion.repository_id,attribute.ref=assertion.ref,attribute.event_name=assertion.event_name" \
    --attribute-condition="assertion.repository_id == '$GITHUB_REPO_ID' && assertion.ref == 'refs/heads/main' && assertion.event_name == 'push'"

step "3. The deployer account and what it may do"
gc iam service-accounts describe "$DEPLOYER_SA" >/dev/null 2>&1 ||
  gc iam service-accounts create "$DEPLOYER" --display-name="Deploys the data agent from GitHub Actions"
retry() {  # a new account is not seen everywhere at once (deploy.sh, step 2)
  local wait
  for wait in 5 10 15 20 25 30; do
    "$@" >/dev/null && return 0
    echo "  not yet; trying again in ${wait}s"
    sleep "$wait"
  done
  "$@" >/dev/null
}
# Runs as the deployer: tokens from this repository's main only (the provider's condition checks the rest)
retry gc iam service-accounts add-iam-policy-binding "$DEPLOYER_SA" --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.repository_id/$GITHUB_REPO_ID"
# Each grant is on one thing, not on the project
retry gc artifacts repositories add-iam-policy-binding "$REPO" --location="$REGION" \
  --member="serviceAccount:$DEPLOYER_SA" --role=roles/artifactregistry.writer
retry gc run services add-iam-policy-binding "$SERVICE" --region="$REGION" \
  --member="serviceAccount:$DEPLOYER_SA" --role=roles/run.developer
retry gc iam service-accounts add-iam-policy-binding "$RUNNER_SA" \
  --member="serviceAccount:$DEPLOYER_SA" --role=roles/iam.serviceAccountUser

step "Values for .github/workflows/ci.yml (not secret)"
echo "workload_identity_provider: projects/$NUMBER/locations/global/workloadIdentityPools/$POOL/providers/$PROVIDER"
echo "service_account: $DEPLOYER_SA"
