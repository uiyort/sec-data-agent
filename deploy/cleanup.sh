#!/usr/bin/env bash
# Delete everything deploy.sh and setup_cd.sh made, then list what is left. Run in the Codespace:  bash deploy/cleanup.sh
#
# Kept on purpose: the project itself (empty, costs nothing) and the budget alert on the billing account.
# The audit bucket is not gone at once: Cloud Logging keeps a deleted bucket for 7 days, and deploy.sh brings it back
# if it runs within them. After that, the audit records are gone for good.
set -uo pipefail  # no -e: one thing already gone must not stop the rest

PROJECT=sec-data-agent
REGION=us-central1
gc() { gcloud --project "$PROJECT" --quiet "$@"; }

gc run services delete data-agent --region="$REGION"
gc artifacts repositories delete agent --location="$REGION"  # with every image in it
gc secrets delete gemini-api-key
gc secrets delete agent-api-keys
gc iam service-accounts delete "agent-runner@$PROJECT.iam.gserviceaccount.com"
gc iam service-accounts delete "deployer@$PROJECT.iam.gserviceaccount.com"
gc iam workload-identity-pools delete github --location=global  # with its provider; restorable for 30 days
gc firestore databases delete --database='(default)'  # with the question counts
gc logging sinks update _Default --remove-exclusions=audit
gc logging sinks delete audit-to-bucket
gc logging buckets delete audit-records --location=global

echo; echo "== What is left (each list should be empty, apart from Google's own _Default and _Required)"
gc run services list --region="$REGION" --format='value(metadata.name)'
gc artifacts repositories list --location="$REGION" --format='value(name)'
gc secrets list --format='value(name)'
gc iam service-accounts list --filter="email~^(agent-runner|deployer)@" --format='value(email)'
gc iam workload-identity-pools list --location=global --format='value(name)'
gc firestore databases list --format='value(name)'
gc logging sinks list --format='value(name)'
gc logging buckets list --location=global --format='value(name,lifecycleState)'
