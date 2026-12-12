#!/bin/bash
# Phases 3-5 of vast/PROCEDURE.md, as one chain: stops at the first failure.
set -o pipefail
R='python3 vast/run_3090.py'
$R train A && $R branch A 0.25B && $R branch A 0.5B && $R evaluate A && $R evaluate A_0.25B && $R evaluate A_0.5B   && $R train B && $R branch B 0.25B && $R branch B 0.5B && $R evaluate B && $R evaluate B_0.25B && $R evaluate B_0.5B   && $R final-test
