#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
checkpoint=${OPENPI_CHECKPOINT:-/media/umi-dev/Extreme Pro/openpi/pi05_umi_original_dual_arm_relative_state_assemblyecu_room2207_20261201_hz30_h32_bs256_30k_29999}
export JAX_PLATFORMS=cuda
export PYTHONPATH="$root/src:$root/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$HOME/miniconda3/envs/openpi-dfh2/bin/python" "$root/scripts/serve_dfh2_assembly.py" --checkpoint "$checkpoint" "$@"
