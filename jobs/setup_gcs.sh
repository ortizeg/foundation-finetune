#!/usr/bin/env bash
# One-time GCS setup for the GPU runner. Prints the commands; --apply runs them.
#
#   PROJECT=<gcp project> BUCKET=<new bucket> USER_EMAIL=<your gcloud login> jobs/setup_gcs.sh [--apply]
#
# It makes a bucket for runs and the label-free data bundle, and a service account
# that can reach only that bucket. You sign URLs as that account (impersonation), so
# no key file exists, and no box ever holds a credential.
set -euo pipefail
: "${PROJECT:?}" "${BUCKET:?}" "${USER_EMAIL:?}"
REGION=${REGION:-us-central1}
SA=ffm-signer@$PROJECT.iam.gserviceaccount.com
APPLY=${1:-}

run() {
  if [ "$APPLY" = --apply ]; then "$@"; else printf '%q ' "$@" && echo; fi
}

run gcloud services enable iamcredentials.googleapis.com --project "$PROJECT"
# create only what is missing, so a re-run after a partial failure works
exists() { [ "$APPLY" = --apply ] && "$@" >/dev/null 2>&1; }
exists gcloud storage buckets describe "gs://$BUCKET" ||
  run gcloud storage buckets create "gs://$BUCKET" --project "$PROJECT" --location "$REGION" \
    --uniform-bucket-level-access --public-access-prevention
exists gcloud iam service-accounts describe "$SA" --project "$PROJECT" ||
  run gcloud iam service-accounts create ffm-signer --project "$PROJECT" --display-name "ffm job URL signer"
run gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member "serviceAccount:$SA" --role roles/storage.objectUser
run gcloud iam service-accounts add-iam-policy-binding "$SA" --project "$PROJECT" \
  --member "user:$USER_EMAIL" --role roles/iam.serviceAccountTokenCreator

echo
echo "Then set:  export FFM_GCS=gs://$BUCKET FFM_SIGNER=$SA FFM_GCS_REGION=$REGION"
[ "$APPLY" = --apply ] || echo "(printed only; re-run with --apply to create these)"
