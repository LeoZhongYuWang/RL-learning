# RM75 Low-Follow Stop Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Reduce the real-policy reference rate and make finite-run stopping measurable and position-limiting before any longer RM75 test.

**Architecture:** Keep policy inference unchanged and configure a 0.125 deployment action scale. Move stop behavior behind explicit site settings, use the controller trajectory-stop command for the next low-speed validation, and record every fresh UDP frame from stop request until stationary confirmation. Preserve slow-stop as a selectable site mode and retain stop-on-error behavior.

**Tech Stack:** Python 3.10, NumPy, RealMan `robotic-arm==1.1.4`, `unittest`, JSON/JSONL.

**Spec:** `/home/zhongyu/.codex/.chatgpt-projects/g-p-6a8d3341667c819191089cec1a9c99b7/output/rm75_udp_20261117/run_fixed_1s_after_prepare_20261117_160023/summary.json`

## Global Constraints

- Do not connect to or move the robot during implementation and automated tests.
- Keep the actor artifact and its hashes unchanged.
- Keep all existing entry, limit, stale-feedback, tracking, and velocity gates.
- A normal or abnormal finite policy run must still request and verify a controller stop.
- The next real run remains one second and requires separate operator execution.

---

### Task 1: Site-configured stop contract

**Files:**
- Modify: `deployment/site.example.json`
- Modify: `deployment/config.py`
- Modify: `deployment/tests/test_deployment.py`

**Interfaces:**
- Consumes: existing `load_config(path, command)` validation.
- Produces: `stop_mode: "slow" | "quick"` and `stop_velocity_threshold_rad_s: float`.

- [x] **Step 1: Add failing configuration tests**

Assert that an unknown stop mode and thresholds outside `[0.002, 0.01]` are rejected.

- [x] **Step 2: Run the focused test and verify failure**

Run `.venv/bin/python -B -m unittest deployment.tests.test_deployment.SDKTests.test_unconfirmed_site_cannot_execute`.

- [x] **Step 3: Add the two example fields and validation**

Use `"stop_mode": "slow"` and `"stop_velocity_threshold_rad_s": 0.003`; validate the enum and finite threshold range.

- [x] **Step 4: Run the focused test and verify pass**

Run the same unittest target and expect `OK`.

### Task 2: Observable quick/slow stop path

**Files:**
- Modify: `deployment/sdk.py`
- Modify: `deployment/runtime.py`
- Modify: `deployment/tests/test_deployment.py`

**Interfaces:**
- Consumes: the two stop settings and an optional JSONL path.
- Produces: `Realman.stop_and_confirm(trace_path=None) -> dict` with mode, frame count, elapsed time, initial/final positions, post-request delta, statuses, and stationary confirmation.

- [x] **Step 1: Add failing quick-stop and trace tests**

Extend `FakeArm` with `rm_set_arm_stop`; verify quick mode calls it, a `0.24 deg/s` sample is above threshold, a `0.12 deg/s` sample is accepted, and fresh stop frames are written.

- [x] **Step 2: Run the focused stop test and verify failure**

Run `.venv/bin/python -B -m unittest deployment.tests.test_deployment.SDKTests.test_stop_waits_for_new_stationary_feedback`.

- [x] **Step 3: Implement selection, threshold, metrics, and JSONL logging**

Serialize each unique `Snapshot` plus mapped velocity and elapsed time. Require 0.1 seconds continuously under threshold.

- [x] **Step 4: Wire runtime to `stop_trace.jsonl`**

Pass `cli.output_dir / "stop_trace.jsonl"` from every motion-owned exit path.

- [x] **Step 5: Run focused and full tests**

Expect all tests to pass without hardware access.

### Task 3: Conservative site values and evidence

**Files:**
- Modify: `deployment/README_zh-CN.md`
- Modify: `deployment/CHANGES_zh-CN.md`
- Modify: `/home/zhongyu/.codex/.chatgpt-projects/g-p-6a8d3341667c819191089cec1a9c99b7/output/rm75_udp_20261117/site.session.json`
- Create: `deployment/reports/sim_validation_scale0125_20261117.json`

**Interfaces:**
- Consumes: simulator option `--policy-action-scale 0.125` and new stop settings.
- Produces: a site file for a separately authorized one-second validation and an offline report.

- [x] **Step 1: Set conservative site values**

Set scale `0.125`, mode `quick`, and threshold `0.003`; do not alter joint, tracking, or velocity limits.

- [x] **Step 2: Run offline simulation validation**

Save the existing validator's scale-0.125 JSON report; do not infer real success from simulation.

- [x] **Step 3: Document semantics and recovery cost**

Explain that quick stop may leave status `9`, requiring controller restart before code-based `prepare-start`, and that `stop_trace.jsonl` is mandatory next-test evidence.

- [x] **Step 4: Run final checks**

Validate site JSON, run the full unittest module, and run `git diff --check` for edited deployment files.

