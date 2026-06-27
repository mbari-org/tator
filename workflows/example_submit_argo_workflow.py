#!/usr/bin/env python3
"""
Submit an Argo Workflows CR via the Kubernetes API — same call as api/main/kube.py:create_workflow.

Usage (from a machine with kubeconfig pointing at your cluster):
  pip install kubernetes pyyaml
  python workflows/example_submit_argo_workflow.py

All tokens below are intentionally fake; replace with real values only in a secure shell/env,
never commit secrets.

For production algorithm manifests, load ``tator-3stage.yml`` (or your stored manifest) with
yaml.safe_load and merge parameters the same way as below instead of MINIMAL_WORKFLOW_YAML.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import yaml

from kubernetes.client import ApiClient, Configuration, CustomObjectsApi
from kubernetes.client.rest import ApiException
from kubernetes.config import load_incluster_config, load_kube_config

# ---------------------------------------------------------------------------
# Inline fake credentials — DO NOT use real tokens in source files.
# ---------------------------------------------------------------------------
FAKE_KUBE_BEARER_TOKEN = (
    "eyJhbGciOiJub25lIn0."  # header alg none — illustration only
    "eyJzdWIiOiJmYWtlLXNlcnZpY2VhY2NvdW50In0."  # payload
    "fake-signature-not-valid"
)
FAKE_CLUSTER_API_SERVER = "https://127.0.0.1:6443"
FAKE_CLUSTER_CA_PEM = """-----BEGIN CERTIFICATE-----
MIIBkTCB+wIJAKexampleFakeBase64DataCAUwCgYIKoZIzj0EAwIwEjEQMA4GA1UEAwwH
ZmFrZS1jYTAKBggqhkjOPQQDAgNIADBHAiEAfakefakefakefakefakefakefakefakef
AKEfakefakefakefakefakefakefakefakefakefakefakefakefakefakefakefakefakefakefake
-----END CERTIFICATE-----
"""

FAKE_TATOR_HOST = "https://tator.example.invalid"
FAKE_TATOR_REST_TOKEN = "0000000000000000000000000000000000000000"
FAKE_PROJECT_ID = "17"
FAKE_MEDIA_IDS = "725699"
FAKE_VERSION_ID = "42"
FAKE_USER_UUID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
FAKE_GROUP_UUID = "ffffffff-eeee-dddd-cccc-bbbbbbbbbbbb"

ARGO_GROUP = "argoproj.io"
ARGO_VERSION = "v1alpha1"
ARGO_PLURAL = "workflows"
NAMESPACE = "default"

# Minimal valid Workflow so this script can run without GPU images or PVCs.
# Swap this string for the contents of tator-3stage.yml when debugging real jobs.
MINIMAL_WORKFLOW_YAML = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: example-submit-fake-
  namespace: default
  labels:
    workflow-type: example
spec:
  entrypoint: main
  arguments:
    parameters:
      - name: project_id
      - name: media_ids
      - name: host
      - name: rest_token
      - name: version_id
  templates:
    - name: main
      container:
        image: docker.io/library/busybox:1.36
        command: ["/bin/sh", "-c"]
        args:
          - |
            set -e
            echo "Example workflow (fake tokens in env for illustration)."
            echo "PROJECT would be {{workflow.parameters.project_id}}"
            echo "HOST would be {{workflow.parameters.host}}"
"""


def merge_workflow_parameters(
    *parameter_lists: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge Argo ``spec.arguments.parameters`` by name (same idea as api/main/kube.py)."""
    merged: dict[str, dict[str, Any]] = {}
    for lst in parameter_lists:
        if not lst:
            continue
        for p in lst:
            if not isinstance(p, dict):
                continue
            name = p.get("name")
            if name is None:
                continue
            merged[name] = dict(p)
    return list(merged.values())


def build_manifest() -> dict[str, Any]:
    manifest: dict[str, Any] = yaml.safe_load(MINIMAL_WORKFLOW_YAML)
    existing = manifest.get("spec", {}).get("arguments", {}).get("parameters", [])
    runtime_params = [
        {"name": "project_id", "value": FAKE_PROJECT_ID},
        {"name": "media_ids", "value": FAKE_MEDIA_IDS},
        {"name": "host", "value": FAKE_TATOR_HOST},
        {"name": "rest_token", "value": FAKE_TATOR_REST_TOKEN},
        {"name": "version_id", "value": FAKE_VERSION_ID},
    ]
    manifest.setdefault("spec", {}).setdefault("arguments", {})["parameters"] = (
        merge_workflow_parameters(existing, runtime_params)
    )
    return manifest


def custom_objects_api_from_kubeconfig() -> CustomObjectsApi:
    load_kube_config()
    return CustomObjectsApi()


def custom_objects_api_from_fake_remote_cluster() -> CustomObjectsApi:
    """
    Same pattern as TatorAlgorithm when alg.cluster is set (api/main/kube.py).
    Uses the fake token/CA above — will not authenticate unless you replace them.
    """
    conf = Configuration()
    conf.host = FAKE_CLUSTER_API_SERVER
    conf.api_key_prefix = "Bearer"
    conf.api_key = {"authorization": FAKE_KUBE_BEARER_TOKEN}
    conf.verify_ssl = True
    conf.ssl_ca_data = FAKE_CLUSTER_CA_PEM
    return CustomObjectsApi(ApiClient(conf))


def custom_objects_api_from_incluster() -> CustomObjectsApi:
    load_incluster_config()
    return CustomObjectsApi()


def submit_workflow(api: CustomObjectsApi, manifest: dict[str, Any]) -> dict[str, Any]:
    try:
        return api.create_namespaced_custom_object(
            group=ARGO_GROUP,
            version=ARGO_VERSION,
            namespace=NAMESPACE,
            plural=ARGO_PLURAL,
            body=manifest,
        )
    except ApiException as e:
        print("--- ApiException (readable) ---", file=sys.stderr)
        print("HTTP status:", e.status, file=sys.stderr)
        print("Reason:", e.reason, file=sys.stderr)
        print("Body:", e.body, file=sys.stderr)
        raise


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--auth",
        choices=("kubeconfig", "incluster", "fake-remote"),
        default="kubeconfig",
        help="How to configure the Kubernetes client (default: kubeconfig).",
    )
    args = parser.parse_args()

    if args.auth == "kubeconfig":
        api = custom_objects_api_from_kubeconfig()
    elif args.auth == "incluster":
        api = custom_objects_api_from_incluster()
    else:
        api = custom_objects_api_from_fake_remote_cluster()

    manifest = build_manifest()
    print("Submitting Workflow manifest (metadata.generateName / entrypoint):", file=sys.stderr)
    print(
        yaml.safe_dump(
            {
                "metadata": manifest.get("metadata"),
                "spec": {"entrypoint": manifest.get("spec", {}).get("entrypoint")},
            },
            default_flow_style=False,
        ),
        file=sys.stderr,
    )

    created = submit_workflow(api, manifest)
    print(json.dumps(created, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
