#!/usr/bin/env bash
# Build the image, push it and run it on Cloud Run. Run in the Codespace, from the repository
# root:   bash deploy/deploy.sh <code version>      e.g. bash deploy/deploy.sh 13e10d9+dirty
#
# Safe to run again: each step looks first and only creates what is missing.
# No key is in this file. Both keys live in Secret Manager; the service is given their names, and Cloud Run puts
# the values into the container's environment when an instance starts.
set -euo pipefail

PROJECT=sec-data-agent
REGION=us-central1  # Cloud Run's free amounts are counted at us-central1 prices
SERVICE=data-agent
REPO=agent
RUNNER=agent-runner  # the service's own account: it may read the two secrets and nothing else
SA="$RUNNER@$PROJECT.iam.gserviceaccount.com"
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPO/agent-api:${1:?usage: bash deploy.sh <code version>}"
IMAGE="${IMAGE//+/-}"  # a tag cannot hold "+"; the version inside the image keeps it
gc() { gcloud --project "$PROJECT" --quiet "$@"; }
step() { echo; echo "== $*"; }

newest_version() {  # the newest enabled version of a secret, or nothing
  gc secrets versions list "$1" --filter=state=enabled --sort-by=~createTime --limit=1 --format='value(name)' \
    2>/dev/null | sed 's|.*/||'
}

step "1. Secrets: gemini-api-key, agent-api-keys"
for secret in gemini-api-key agent-api-keys; do
  gc secrets describe "$secret" >/dev/null 2>&1 || gc secrets create "$secret" --replication-policy=automatic
done
if [ -z "$(newest_version agent-api-keys)" ]; then
  # One key for the evals, made here and never printed. It is read from Secret Manager when needed.
  python3 -c 'import secrets; print(secrets.token_urlsafe(32) + ":eval", end="")' |
    gc secrets versions add agent-api-keys --data-file=- >/dev/null
  echo "agent-api-keys: made a key for user eval (not shown)"
fi
GEMINI_VERSION=$(newest_version gemini-api-key)
if [ -z "$GEMINI_VERSION" ]; then
  echo "gemini-api-key has no value yet. Add it in the console (Secret Manager > gemini-api-key > New version)," \
       "then run this again. Nothing was deployed."
  exit 1
fi
KEYS_VERSION=$(newest_version agent-api-keys)
echo "using gemini-api-key version $GEMINI_VERSION, agent-api-keys version $KEYS_VERSION"

step "2. The service's account: $SA"
gc iam service-accounts describe "$SA" >/dev/null 2>&1 ||
  gc iam service-accounts create "$RUNNER" --display-name="Runs the data agent"
# A new account is not seen everywhere at once: right after it is created, one request can find it and the next
# can be told it does not exist (seen on the first run, 12-17). So try again, waiting longer each time.
grant() {
  local secret=$1 wait
  for wait in 5 10 15 20 25 30; do
    gc secrets add-iam-policy-binding "$secret" --member="serviceAccount:$SA" \
      --role=roles/secretmanager.secretAccessor >/dev/null && return 0
    echo "  could not grant $secret yet; trying again in ${wait}s"
    sleep "$wait"
  done
  gc secrets add-iam-policy-binding "$secret" --member="serviceAccount:$SA" \
    --role=roles/secretmanager.secretAccessor >/dev/null
}
for secret in gemini-api-key agent-api-keys; do
  grant "$secret"
done

step "2b. Question counts: Firestore (default) database, $SA may read and write it"
# One count document a day, shared by every instance and kept across restarts (src/agent/api.py, FirestoreQuota).
# The free tier (default database only) is 50,000 reads and 20,000 writes a day; a question takes 2 reads, 1 write.
gc services enable firestore.googleapis.com
gc firestore databases describe --database='(default)' >/dev/null 2>&1 ||
  gc firestore databases create --database='(default)' --location="$REGION" --type=firestore-native
# A project's policy is read, changed and written back; another change in between makes it fail (seen 12-18)
for wait in 5 10 20 0; do
  gc projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" --role=roles/datastore.user \
    --condition=None >/dev/null && break
  [ "$wait" = 0 ] && exit 1
  echo "  policy changed under us; trying again in ${wait}s"
  sleep "$wait"
done

step "3. Where the records go: audit 365 days in its own bucket, traces 30 days in _Default"
# A new sink takes a few minutes to start: twice on 12-17/18 the first audit record, 1-2 minutes after the sink was
# made, still went to _Default (kept 30 days, not lost). Every later one went to audit-records.
state=$(gc logging buckets describe audit-records --location=global --format='value(lifecycleState)' 2>/dev/null || true)
case "$state" in
  "") gc logging buckets create audit-records --location=global --retention-days=365 \
        --description="Audit records of the data agent (one per answer)" ;;
  DELETE_REQUESTED) gc logging buckets undelete audit-records --location=global ;;  # within 7 days of cleanup.sh
esac
AUDIT='resource.type="cloud_run_revision" AND jsonPayload.kind="audit"'
gc logging sinks describe audit-to-bucket >/dev/null 2>&1 ||
  gc logging sinks create audit-to-bucket \
    "logging.googleapis.com/projects/$PROJECT/locations/global/buckets/audit-records" --log-filter="$AUDIT"
gc logging sinks describe _Default --format='value(exclusions[].name)' | grep -qw audit ||
  gc logging sinks update _Default --add-exclusion="name=audit,filter=$AUDIT"  # not a second copy for 30 days

step "4. Image: $IMAGE"
gc artifacts repositories describe "$REPO" --location="$REGION" >/dev/null 2>&1 ||
  gc artifacts repositories create "$REPO" --location="$REGION" --repository-format=docker
gcloud auth configure-docker "$REGION-docker.pkg.dev" --quiet >/dev/null 2>&1
docker build --quiet --build-arg CODE_VERSION="$1" -t "$IMAGE" .
docker push --quiet "$IMAGE"

step "5. Deploy $SERVICE"
# max 1 / min 0: see docs/tradeoffs.md, decision 5. --no-invoker-iam-check: anyone can reach the URL, and the API's own X-API-Key
# decides who gets an answer (decision 2). Secrets pinned to a version, as Google recommends for env vars.
gc run deploy "$SERVICE" --image="$IMAGE" --region="$REGION" --port=8000 \
  --service-account="$SA" --max-instances=1 --min-instances=0 --cpu=1 --memory=1Gi \
  --update-secrets="GEMINI_API_KEY=gemini-api-key:$GEMINI_VERSION,AGENT_API_KEYS=agent-api-keys:$KEYS_VERSION" \
  --update-env-vars=AGENT_QUOTA_STORE=firestore --no-invoker-iam-check
URL=$(gc run services describe "$SERVICE" --region="$REGION" --format='value(status.url)')

step "6. Smoke check"
echo "$URL/health -> $(curl -s -o /dev/null -w '%{http_code}' "$URL/health")"
echo "$URL/ask without a key -> $(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/ask" \
  -H 'Content-Type: application/json' -d '{"question": "q"}')"
