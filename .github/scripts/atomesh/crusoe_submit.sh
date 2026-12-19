#!/usr/bin/env bash
# crusoe_submit.sh [pd_matrix.py filters, e.g. --suite accuracy --model Kimi-K3-MXFP4 --case <name>]
#
# Submits ATOMesh cells on Crusoe under the submitter's own Spur account and
# returns once each job is queued: the login node is shared, so no monitor may
# stay running there. Each job writes its logs under ATOMESH_LOG_ROOT.
#
# Site settings come from the environment:
#   ATOMESH_SLURM_ACCOUNT, ATOMESH_SLURM_PARTITION, ATOMESH_SLURM_QOS
#   ATOMESH_LOG_ROOT       shared directory for the jobs' logs
#   ATOMESH_MODEL_ROOT     directory holding <org>/<model> as models_atomesh.yaml names them
#   ATOMESH_SLURM_EXCLUDE  optional comma-separated nodes to keep the jobs off
#   ATOMESH_IMAGE          optional image override
#   ATOMESH_ATOM_SOURCE    image (default): servers run the ATOM and Mesh router
#                          installed in the image; mounted: this checkout, Mesh built from it
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
: "${ATOMESH_SLURM_ACCOUNT:?}" "${ATOMESH_SLURM_PARTITION:?}" "${ATOMESH_SLURM_QOS:?}"
: "${ATOMESH_LOG_ROOT:?}" "${ATOMESH_MODEL_ROOT:?}"
export ATOMESH_SLURM_ACCOUNT ATOMESH_SLURM_PARTITION ATOMESH_SLURM_QOS ATOMESH_LOG_ROOT ATOMESH_MODEL_ROOT
export ATOMESH_SLURM_SUBMIT_RUNNER=crusoe-mi355-sbatch
# The config names these; empty node lists let Spur pick the nodes.
export ATOMESH_1P1D_NODES="${ATOMESH_1P1D_NODES-}" ATOMESH_2P1D_NODES="${ATOMESH_2P1D_NODES-}"
# The rails don't route to each other: prefill DP rank i must send its KV to decode
# DP rank i, on the same GPU and NIC index, or MoRI IO's writes never complete.
export ATOMESH_PD_RANK_MAPPING_POLICY="${ATOMESH_PD_RANK_MAPPING_POLICY:-idx2idx}"
export ATOMESH_ATOM_SOURCE="${ATOMESH_ATOM_SOURCE:-image}"
if [[ "${ATOMESH_ATOM_SOURCE}" == "mounted" ]]; then
  export ATOMESH_BUILD_MESH=true
fi
export ATOMESH_SUBMIT_DETACH=1
# Crusoe fabric settings for the servers:
#   NCCL_NET=Socket, NCCL_IB_DISABLE=1
#                           the image's RCCL can't register its buffers with the AINIC
#                           NICs (ibv_reg_mr fails), so its cross-node traffic, small
#                           next to MoRI's, goes over TCP
#   MORI_IB_PATH_MTU=1024   rail MTU differs between nodes, and MoRI takes each QP's
#                           path MTU from the local port: a mixed pair drops every packet
#   MORI_GPU_ARCHS=gfx950   MoRI's JIT fails building for the other archs
#   MORI_ENABLE_HOST_PROXY  required with the AINIC NICs
#   HSA_NO_SCRATCH_RECLAIM  the nodes' MEC firmware predates the RCCL reclaim fix
export ATOMESH_ENV_NCCL_NET="${ATOMESH_ENV_NCCL_NET:-Socket}"
export ATOMESH_ENV_NCCL_IB_DISABLE="${ATOMESH_ENV_NCCL_IB_DISABLE:-1}"
export ATOMESH_ENV_MORI_IB_PATH_MTU="${ATOMESH_ENV_MORI_IB_PATH_MTU:-1024}"
export ATOMESH_ENV_MORI_GPU_ARCHS="${ATOMESH_ENV_MORI_GPU_ARCHS:-gfx950}"
export ATOMESH_ENV_MORI_ENABLE_HOST_PROXY="${ATOMESH_ENV_MORI_ENABLE_HOST_PROXY:-1}"
export ATOMESH_ENV_HSA_NO_SCRATCH_RECLAIM="${ATOMESH_ENV_HSA_NO_SCRATCH_RECLAIM:-1}"
# Login nodes can run out of local disk; keep temporary files on shared storage.
export TMPDIR="${ATOMESH_LOG_ROOT%/}/tmp"
mkdir -p "${TMPDIR}"

cd "${REPO_ROOT}"
matrix="$(mktemp "${TMPDIR}/matrix.XXXXXX.json")"
python3 .github/scripts/atomesh/pd_matrix.py "$@" ${ATOMESH_IMAGE:+--image "${ATOMESH_IMAGE}"} --output "${matrix}"
python3 -c 'import json, sys
for cell in json.load(open(sys.argv[1]))["include"]:
    print(json.dumps(cell, separators=(",", ":")))' "${matrix}" |
  while IFS= read -r cell; do
    bash .github/scripts/atomesh/pd_submit.sh --cell-json "${cell}" --result-dir "${ATOMESH_LOG_ROOT%/}/results" < /dev/null
  done
