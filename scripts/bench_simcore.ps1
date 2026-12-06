# Phase 0 Standardized SimCore Unification Benchmark Script
# Runs:
#   1. 1T / 24T Pure Rollout (`Engine` vs `FastEngine`), 1T / 24T GNRPA, 16T Endgame DFS
#   2. 571-capture strict audit (`review-compact.gkc`, 24T)
$ErrorActionPreference = "Stop"

Write-Host "Building release binaries..." -ForegroundColor Cyan
cargo build --release --bin gakumas
cargo build --release -p engine-bench --example simcore_bench

Write-Host "`nRunning SimCore throughput benchmark (Rollout / GNRPA / Endgame DFS)..." -ForegroundColor Cyan
.\target\release\examples\simcore_bench.exe

Write-Host "Running 571-capture strict audit (24T)..." -ForegroundColor Cyan
.\target\release\gakumas.exe audit data\review-compact.gkc -m data\master.gkmp -j 24
