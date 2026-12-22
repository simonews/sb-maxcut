# Changelog

All notable changes to this project, one section per delivery. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- README rewritten: results, short names of the implementations, quick start, reproduction.
- Comments and notes tidied. No code changes: the measurements remain those of the tag `fase-21`.

## [F21-R5] - 2026-12-22

### Fixed

- sbmc_e11.py stopped with "all_gather_perf validation failed" in the Kaggle session of phase 21
  (the first session failed at the same step, but its logs are lost). f21k.sh runs nccl-tests with
  NCCL_DEBUG=INFO and the messages of NCCL cut the first row of the table (1 MiB) after the root:
  the parser read a word of the message as the #wrong column. performance() now removes the
  messages and joins the two parts of the row, and an incomplete row is an error instead of being
  skipped. New case in test_sbmc_e11. The analysis of phase 16 (no messages in its table) is
  unchanged.
- test_sbmc_e2 failed on Kaggle because the check of a missing --previous folder did not filter the
  two sitecustomize lines of the Kaggle image, as the other tests do.

### Added

- results/f21/kaggle: the session of 2026-12-21 (commit b09c952). Its summary.txt keeps the FAIL
  lines of the two defects above. e11/analysis and logs/9_analysis_redone.log were produced on the
  laptop with the corrected sbmc_e11.py from the data of the archive: 80/80 equal comparisons.
  Correction by cldArchitect.

## [F21-R4b] - 2026-12-20

### Fixed

- test_sbmc_v1 and test_sbmc_e11 failed in the laptop repository, at the build of the first stage
  of f21all.sh (ctest 74/76), because they assumed files missing from the reduced tree in which
  F21-R4 was delivered and reviewed. test_sbmc_v1 expected exit 1 from params on G63 of
  f18_e8_fp32.toml, but results/f18/e8/fp32/G63 is in git: the check now runs in a root of the
  test with the campaign, its selection and the row of G22 only. The regression of test_sbmc_e11
  compared the names in the committed analysis/ folder of phase 16 with the produced ones without
  plots, but the committed folder has plots/ too: plots/ is left out on both sides. No change to
  the analyses or the scripts. Checked with the full results/ of fase-21: cpu and cpu-strict
  53/53. Correction by cldArchitect.

## [F21-R4] - 2026-12-20

### Added

- Add scripts/kaggle/f21k.sh (F21-C4): the last Kaggle session (GPU T4 x2). Context (HEAD equal
  to --commit, else STOP; FROZEN with f21_frozen_check of scripts/laptop/f21common.sh; two GPUs
  of compute capability 7.5; venv and K2000 as f20k.sh), one build of the preset t4 with MPI and
  NCCL 2.28.9 (ctest 81 with the skips of f20k.sh on sm_75), the roofs of round 1 on device 0
  (e4t4/micro_start.csv; bmma256 must be SKIP), nccl-tests with the transport of NCCL_DEBUG=INFO,
  E11 again with the groups, sizes and options of f16k.sh (35 configurations and CAPACITY_NP1)
  and one replica file per configuration in e11/raw/replicas, M3 (72 configurations: n 20000
  and 80000, R 256, 1024, 2048, C 1, 2, 4, bits or not, NCCL and MPI), long (the six strong
  configurations at 20000 with M = clamp(ceil(5000 / t), 20, 20000)), P2P as INFO
  (NCCL_P2P_LEVEL=SYS: all_gather_perf, m2-nccl and m3-nccl-c4-bits at 80000 R 1024), the
  analysis of E11 with --previous (phase 16) and --micro, E4 on the T4 (the plan t4, INFO for
  the budget), the roofs of round 2, the analysis of E4-T4, the telemetry of nvidia-smi for all
  the measurements, the key lines of the analyses in summary.txt, the secret scan and the
  archive sbmc_f21k_<label>_<date>.tar.gz with the lines ARCHIVE and DOWNLOAD NOW. --smoke runs
  it on one GPU of the laptop. The header has the notebook cells and the estimate with its
  calculation.

### Changed

- python/sbmc_e11.py: the tags e11_m3 (m3-<nccl|mpi>-c<1|2|4>[-bits], two ranks, the M3 rank
  lines with replica_blocks and sign_bits), e11_long (any step count not below the common one)
  and e11_p2p; the receive model of M3 with sign bits ((p - 1) N_loc R / 8 + 8 R bytes per step;
  with C > 1 the communication share is an upper bound of the exposed part); e11_m3.csv,
  e11_equal.csv (best_cut, best_step and final_cut of every (rep, replica) of the replica files,
  equal and the first differing index), e11_long.csv, e11_previous.csv (--previous) and
  e11_roof.csv (--micro: the equivalent TOPS over p times the imma roof); the lines E11_M3,
  E11_EQUAL (with E11_EQUAL_DIFF and E11_EQUAL_MISSING), E11_LONG, E11_P2P, E11_PREVIOUS and
  E11_ROOF before E11_DONE; the plots m3_<n> and long. Without the new groups and options the
  outputs on the phase-16 folder are those committed (a note on stderr when raw/replicas is
  missing).
- python/sbmc_e4.py: the plan t4 (--plan t4 --dir DIR for analyze and as the first arguments of
  plan_main): dense_n8000_s1 and dense_n20000_s1, g1, g2, g3b, g4b1, g9 and g6-fp16, R 1 to
  2048 (144 points, 12 probes), no CPU series and no E4b; the files e4t4_steps.csv,
  e4t4_cross.csv (5 pairs), e4t4_winners.csv and e4t4_roofs.csv, the plots steps_vs_r and
  roofline of the two instances and the lines ROOF, WINNER, CROSS, FRACTION, CLOCK and E4T4_DONE.
  The laptop plan is the default and its outputs do not change.
- tests/python/test_sbmc_e11.py: a synthetic tree with the groups m3 (replica files, one of them
  different), long and p2p, --previous and --micro on values computed by hand, the errors of the
  new groups and the regression on the phase-16 folder (the files of its analysis/ folder).
- tests/python/test_sbmc_e4.py: the plan t4 in process, plan_main --plan t4 (series, steps,
  counts), analyze --plan t4 on a synthetic campaign of its 144 points and the usage errors; the
  helpers of the synthetic campaign split in write_points and write_micro (same tree).
- README.md: the Kaggle section describes f21k.sh (the two notebook cells, the duration, the
  budget, the download).

### Notes

- No new registered test: 53 tests in cpu and cpu-strict, 76 in cuda, 73 in t4, 81 in t4 with
  MPI and NCCL. The solver code is that of fase-20 (D1).
- By the timestamps of the rows of the E11 of phase 16 the session takes about 320 minutes, M3
  alone about 147 (36 configurations at 80000 of 190 to 272 s each, the host check of the cuts
  taking 33 s of every call): with a budget of 240 minutes M3 would end around minute 245 and
  long would be skipped (PARTIAL), and E4-T4 too (INFO).
- No GPU in the delivery environment: f21k.sh ran with simulated nvidia-smi, mpiexec,
  sbmc_multi, sbmc_run, sbmc_bench, cmake, ctest, make, the clone of nccl-tests and the setup
  scripts; the two analyses ran for real on their outputs.
- Review by cldArchitect before the commit: the default budget of f21k.sh is 360 minutes (the
  estimate of about 320 with a margin, so that the whole session runs with the cell as it is), and
  the header and the README suggest Save & Run All (Commit), which needs no browser and keeps
  /kaggle/working as the output of the version; the notebook cell ends the call of f21k.sh with ||
  echo "f21k.sh exit $?", so that the cell succeeds and Save & Run All completes also after a FAIL
  or a PARTIAL (the verdict stays the last lines of summary.txt). The telemetry of nvidia-smi takes
  one sample per second instead of 500 ms: at 500 ms e11/gpu_log.csv would reach about 4 MB in a
  session of about 5 h (984 KB for the 70 minutes of E11 in phase 16), close to the 5 MB of a file
  in git; sbmc_run still records the telemetry of every row of E4-T4. Answers to the questions of
  the delivery: ROOFS_END stays out of the verdict (the analysis of E4-T4 uses the roofs of round 1
  when the end is incomplete); a missing K2000 does not stop the session (only test_k2000 needs it,
  and its skip is allowed). Checks: cpu and cpu-strict 53/53 without skips or warnings; flake8,
  shellcheck -x clean; sbmc_e11 on the phase-16 folder identical before and after and equal to the
  committed analysis/ (the plots aside); the laptop plan of sbmc_e4 identical before and after on
  the synthetic campaign of its test (408 points, plots aside).

## [F21-R3] - 2026-12-19

### Added

- Add apps/sbmc_trajectory.cpp (V1): C0 or C1 with the full trace on one instance, dt and c0 with
  the rules and functions of sbmc_run (auto, lambda, values; the spectrum once), and three CSV
  files: PREFIX_traj.csv (the positions and momenta of K spins i_k = floor(k n / K) of Q replicas
  at the steps 0, E, 2E, ... and M), PREFIX_cut.csv (the cut of every replica at every step, with
  the cut functions of the library) and PREFIX_hist.csv (the positions of replica 0 in B bins of
  [-1, 1]); one line on stdout with dt, c0, a0, W and the best cut. It checks final_cut, best_cut
  and best_step of every replica against the cuts of the trace (bSB on the evaluated steps only)
  before writing, and stops on a trace above 2^31 bytes. CPU only, built in every preset.
- Add python/sbmc_e4.py: the plan of E4 (408 points, 35 probes, the steps of every point from the
  probe and the points before it for repetitions of about 2000 ms, E4b) shared with the campaign
  script, and the analysis: e4_steps.csv (median, quartiles, gops = 4 nnz R / t, traffic models
  of every series, intensity, compute and DRAM roofs, roof fraction, algorithm and tuning of the
  report lines, telemetry), e4_cross.csv, e4_winners.csv, e4_roofs.csv, e4b.csv, the plots
  steps_vs_r, roofline, e4b and telemetry and analysis.txt (ROOF, NOTE, WINNER, CPU, CROSS,
  FRACTION, CLOCK, E4B, E4_DONE). New traffic models from src/gpu: g6-P, g9 and g5 on the CSR
  of G81.
- Add python/sbmc_v1.py: params (the options of a configuration of a campaign restricted to those
  of sbmc_trajectory, and dt and c0 of its first CSV row) and analyze (traj, hist and cut of
  every case, quality_time of G22, G55, G81 and K2000 with the points of the quality_time of
  sbmc_e3.py, v1_figures.csv).
- Add scripts/laptop/f21e4.sh (E4 and E4b with the roofs at the start and at the end, the
  continuous log of nvidia-smi, resumable, a series stopped after a point that fails twice),
  scripts/laptop/f21v1.sh (the three cases of V1 on the CPU with the parameters of E3 and E8) and
  scripts/laptop/f21all.sh (pre-flight, keep Windows awake with SetThreadExecutionState, the four
  stages in order with SKIP of the stages already PASS on HEAD, --force, stop at the first error,
  results/f21/all_summary.txt).
- Add tests/python/test_sbmc_trajectory.py (label apps: against sbmc_trace bit for bit, the cuts,
  C1 with 1 and 4 threads, the errors), test_sbmc_e4.py and test_sbmc_v1.py (label python),
  registered in tests/CMakeLists.txt: 53 tests in cpu and cpu-strict, 76 in cuda.

### Changed

- apps/CMakeLists.txt: the target sbmc_trajectory (sbmc::flags, sbmc::cpu, sbmc::cli11, outside
  CUDA, in the list of the runtime DLLs on Windows) and the comment at the top.
- scripts/laptop/f21common.sh: EXPECTED_TESTS 76; f21_build_cuda also requires the executables of
  F21_BUILD_APPS (set by f21e4.sh and f21v1.sh), to reuse the build and after it; new
  f21_python_check, f21_gset_check, f21_k2000_check and f21_summary_verdict.
- scripts/laptop/f21e2.sh and f21e3.sh: "73/73" becomes "76/76" in the header, nothing else.

### Notes

- The solver code is that of fase-20 (D1): one new application and its line in
  apps/CMakeLists.txt.
- No GPU in the delivery environment: f21e4.sh and f21all.sh ran with simulated sbmc_run,
  sbmc_bench, nvidia-smi and powershell.exe; sbmc_trajectory, its test and f21v1.sh ran with the
  cpu build (f21v1.sh on a reduced E3 of the cpu build: c1, c2 and c4 in place of the GPU
  variants, steps 50 and 100, R 16).
- Review by cldArchitect before the commit: f21all.sh did not record a real Ctrl+C. Ctrl+C reaches
  the stage and f21all.sh; bash ran the trap "exit 130" as soon as the stage had exited, so no
  INTERRUPTED line and no results/f21/all_summary.txt were written (the delivery tested a stage
  that exits with 130 by itself, not a SIGINT to the process group). The trap now sets a flag
  during a stage, stage() writes "STAGE <name> INTERRUPTED" and the verdict INTERRUPTED (exit
  130), and outside a stage the run ends with "INTERRUPTED: outside a stage"; checked with SIGINT
  sent to the process group during a stage and while keep_awake starts. sbmc_v1.py takes the
  points of quality_time from the rows "point" of results/f21/e3/quality_equal_time.csv, written
  by sbmc_e3.py analyze from the same points, instead of measuring them again from the replica
  files of raw/, which are not in git: V1 analyze also runs from a clone. above_dram of
  e4_steps.csv is 1 when gops exceeds the DRAM roof at the intensity of the point (it was
  roof_fraction > 1, which also counted a point above a compute roof alone); test_sbmc_e4 checks
  it. The secondary axis of traj_<case> is p(t_m) / a0 = 1 - m / M at the state of step m (it
  was the pressure of the next step). Checks: cpu and cpu-strict 53/53 without skips or warnings
  (test_k2000 with the file); flake8, shellcheck -x and clang-format 18 clean; sbmc_trajectory
  with the cpu build on G22 (dSB M 1000; bSB with ARGS from params on f18_e8_fp32.toml, dt and
  c0 equal to the row) and on K2000 (dSB M 2000, 15 s on two cores), check=PASS, plots traj, hist
  and cut looked at; f21all.sh in a sandbox repository: PASS, SKIP, FAIL, INTERRUPTED during a
  stage and outside, KEEP_AWAKE with a stand-in stopped at the end, usage.

## [F21-R2] - 2026-12-19

### Added

- Add bench/configs/f21_e3.toml, the E3 of phase 21 (D1, D3, D5): G1, G11, G14, G22, G43, G48,
  G55, G63, G70, G81 and K2000 with the selections of results/f07/e2/selected.csv and
  results/f21/e2/selected.csv. References on the full grid of steps: dsb_g5 (G-set), dsb_g2k
  (G2 on K2000), dsb_c1, sa_c2 and sa_g8 (R 4096); variants at the transferred configuration,
  with their replicas compared: dsb_g2, dsb_g4, dsb_g1 (n <= 5000), dsb_g9 and dsb_c4 (K2000);
  TTS(R) at R 256, 1024, 4096, 16384: dsb_g5_r (G22), dsb_g2k_r (K2000), sa_c2_r and sa_g8_r
  (G22, K2000). 340 + 31 + 24 = 395 configurations; the header has the estimate (about 5.4 h).
- Add scripts/laptop/f21e3.sh: the checks of f21e2.sh with the G-set of data/gset, K2000 with
  the SHA-256 of data/README.md and D12 complete (results/f21/r1/summary.txt with
  F21E2_VERDICT: PASS and the rows of dsb and sa of results/f21/e2/selected.csv for G22, G43,
  G48, G55, G63, G70, G81), the shared build, the dry run (395 minus the configurations of the
  methods without a selection), the resumable campaign, sbmc_e3.py analyze and the summary in
  results/f21/r2/summary.txt with EQUAL and the E3 lines of the common level.
- Add to scripts/laptop/f21common.sh the steps shared by f21e2.sh and f21e3.sh: f21_tree_check
  and f21_check_git_status (changes allowed only under results/f21/), f21_modes_check,
  f21_toolkit_check, f21_driver_check, f21_power_check, f21_build_cuda (marker
  results/f21/build_summary.txt with the commit and the fingerprint of the code, git ls-tree -r
  HEAD without results/: a commit of results alone keeps the build), f21_run_campaign and
  f21_campaign_status.
- Add to python/sbmc_campaign.py the optional keys of [[method]]: algo (free id), selection as
  an array of files (exactly one gives the row of an instance), replicas (an integer or an array
  of distinct values, suffix _R<R>), reps, warmup, instances and compare (validated: existing
  methods of the same algorithm). The dSB variant g4 is accepted (sbmc_run with its default
  --bit-encoding auto).
- Add to python/sbmc_e3.py the analysis of campaigns with several methods per algorithm (roles
  reference, variant and tts_r; platforms cpu and gpu): e3_summary.csv, e3_tts.csv,
  e3_ratios.csv (groups dsb_gpu, dsb_cpu, sa_cpu, sa_gpu, the four ratios with the conservative
  interval and the min_ columns), e3_variants.csv (replicas compared by global index, equal and
  the first index that differs), e3_tts_r.csv, quality_equal_time.csv with N methods, the fixed
  budget of 60000 ms and p1000, p995, p990, the plots tts_bars_<f>, quality_time_<instance> and
  tts_r_<instance>, and the lines E3, E3_EQUAL and E3_DONE.

### Changed

- python/sbmc_campaign.py: the rules that looked at the id of a method for its algorithm look
  at algo; the commands and the status use the replicas, reps and warmup of the configuration.
  Dry runs of f07_e2, f07_e3, f11_e2, f15_gset_g2, f15_gset_g5, f18_e8_tune and f21_e2
  (and f07_e9, f18_e8_fp16, f18_sbref, f07_dwave) are identical to those of F21-R1.
- python/sbmc_e3.py: the campaign of phase 07 (f07_e3.toml) gives the same files and lines as
  before; transferred_steps uses the selection of the runner.
- scripts/laptop/f21e2.sh uses the shared functions: the tree may have changes under
  results/f21/ (GIT_STATUS says "in results/f21/"), the build marker is
  results/f21/build_summary.txt; steps, other lines and verdict unchanged.
- tests/python/test_sbmc_campaign.py (every new key and its errors, g4, a real campaign with the
  cpu build) and tests/python/test_sbmc_e3.py (a fake campaign with seven methods and two
  selection files, success_within, budget_range).

### Notes

- The solver code is that of fase-20 (D1): only python/, scripts/, bench/ and tests/ changed.
- No GPU in the delivery environment: the scripts ran with simulated tools; the campaign and
  the analysis of the laptop are not verified here. A small real campaign on G11 with the cpu
  build (C1 and C2, two selection files, R as an array, reps and warmup per method, compare)
  gave equal=1 for C2 against C2 at other R and reps and for C1 against C1 at another R, and
  equal=0 against C2 with seed 2.
- Review by cldArchitect before the commit: f21e3.sh counted the configurations of the dry run
  from the lines "run:" alone and read every line "skip:" as a method without a selection, but
  a dry run after an interruption prints "skip: <command>" for the complete configurations: the
  resumed campaign would have stopped at DRY_RUN ("unexpected line"). The count is now every
  line "run:" or "skip:" with a command, and only the lines "skip: instance ..." are the methods
  without a selection (checked on a fresh and a resumed dry run, with and without a row none:
  395 and 379). The estimate of f21_e3.toml and f21e3.sh uses the gains of G8 over C2 per
  replica measured in F20-R2 at R 4096 (1.13 on K2000 to 2.79 on G77) instead of 3.9: sa_g8
  about 2.4 h, the campaign about 5.4 h. Checks with the real files (G-set, the tuning files of
  F21-R1, K2000): dry runs of f07_e2, f07_e3, f07_dwave, f11_e2, f15_gset_g2, f15_gset_g5,
  f18_e8_tune, f18_e8_fp32, f18_e8_fp16, f18_e8_tf32, f18_e8_bf16, f18_sbref and f21_e2 and the
  status of the first eight identical before and after; f21_e3 with a selection of D12 built
  from results/f11/e2: 395 configurations in the order of the table; the SHA-256 of K2000 read
  from data/README.md equals the file. A small real campaign with the cpu build on G11 and a
  dense instance of 300 nodes (references C1 and C2 on two selection files, C2 at R 48 with
  compare, C4 at the transferred configuration against C1, C1 with its own reps and warmup, C2
  at R 8, 16, 64): every E3_EQUAL with equal=1, also C4 against C1 natively with AVX-VNNI, the
  six CSV files and the three kinds of plot. cpu and cpu-strict 50/50 without skips or
  warnings; flake8 and shellcheck clean.

## [F21-R1] - 2026-12-19

### Added

- Add bench/configs/f21_e2.toml, the E2 of phase 21 (D12) on the frozen code of the tag
  fase-20: dSB (G5) and SA (C2) on G23, G58, G60, G77 and the new tuning instances G44 and
  G49, with f 0.25 to 2.0, a 0.5 to 4.0 and wider steps (125 to 8000), 304 configurations per
  method and 608 in all, every target the best-known value. G60 has the families G55 and G70.
- Add scripts/laptop/f21common.sh, sourced, with f21_frozen_check: it prints "FROZEN: PASS
  base=... head=... added=..." or "FROZEN: FAIL ..." and returns 0 or 1. The tag fase-20 must
  resolve to c390d4a, HEAD must descend from it, and src, include, cmake, third_party,
  CMakeLists.txt, CMakePresets.json and apps may differ from it only by added files under apps/
  and a modified apps/CMakeLists.txt, with no change in the working tree.
- Add scripts/laptop/f21e2.sh: the checks (branch, tree, modes, FROZEN, toolkit, driver 621.47,
  power limit, data and their SHA-256), the build and ctest of the cuda preset once for each
  HEAD, the dry run of 608 configurations, the resumable campaign, the analysis with
  --previous results/f11/e2 and the summary in results/f21/r1/summary.txt, with the line
  REPRO_F11 for the 612 comparison rows with phase 11.
- Add to python/sbmc_e2.py: one row of selected.csv for each evaluation instance of the
  family; the last column grid_edge (the parameters of the choice on the border of the grid of
  its method and instance: steps_min, steps_max, a_min, a_max, b_min, b_max, f_min, f_max);
  "edge=" on the lines "E2 ..."; the option --previous DIR, which writes
  previous_comparison.csv and selection_change.csv and prints E2_PREVIOUS and E2_SELECTION;
  rotated labels of the x axis of tts_e2.png when ids are long or many.
- Add G44 (1000 nodes, 9990 edges, 6650, best_known) and G49 (3000 nodes, 6000 edges, 6000,
  optimal) to data/best_known.csv, checked on 2026-12-19 on the sources of G43 and G48.

### Changed

- python/sbmc_campaign.py: the key family of an instance is a string or a non-empty array of
  distinct ids; instances.csv and e2_summary.csv write it as the ids joined by ";".
  _selected_row takes first the row of the method whose evaluation_instance is the instance;
  without one, the rows whose tuning_instance is the instance, which must be equal in every
  other column; else it fails with the count. The commands of f07_e3, f11_e2, f15_gset_g2 and
  f15_gset_g5 are identical to those of F20.
- python/sbmc_g5.py reads the selected.csv of phase 11 (21 columns) and the new one (22
  columns). Not in the specification: without it results/f11/e2/selected.csv would be rejected.
- tests/core/test_results.cpp expects the 20 rows of data/best_known.csv, with the indices
  that moved. Not in the specification: the test failed with the two new rows.
- tests/python/test_data.py (20 rows; n and m of the G-set rows against the first line of the
  file when it is in data/gset or data/raw/gset), test_sbmc_campaign.py (family, _selected_row)
  and test_sbmc_e2.py (family of two instances, grid_edge, --previous, tick_rotation).
- data/README.md: G44, G49 and the check of n and m.

### Notes

- The solver code is that of fase-20: src, include, cmake, third_party, CMakeLists.txt,
  CMakePresets.json and the existing apps are unchanged.
- No GPU in the delivery environment: the scripts ran with simulated tools; the campaign and
  the analysis of the laptop are not verified here. The number of nodes and edges of G44 and
  G49 could not be checked on the files (the G-set host is not reachable from the delivery
  environment).
- Review by cldArchitect before the commit: the six tuning files (G23, G44, G49, G58, G60, G77)
  taken from the cross-check copy heri-espino/maxkcut have the SHA-256 of data/gset/SHA256SUMS
  (G60 with its CRLF line endings restored); with them test_data checks n and m of G44 and G49
  (1000 9990, 3000 6000) and G49 is bipartite with 6000 edges of weight +1. Dry runs with the real
  files and K2000: f21_e2 608 configurations (96 on G23, G58, G60, G77, 112 on G44 and G49);
  f07_e2, f07_e3, f11_e2, f15_gset_g2, f15_gset_g5 and f18_e8_tune identical before and after.
  Two small real campaigns on G11 with the cpu build (C1 and C2, R 64), the second a superset
  of the first: --previous gives 24 equal rows of 24, a family of two instances gives two rows
  of selected.csv, and a transfer campaign resolves the selection for an evaluation instance and
  for a tuning instance with two equal rows. Corrections: test_data names the folder of the
  file (gset/ or raw/gset/), flake8 E128 in sbmc_e2.py, f21_e2.toml in its docstring. cpu and
  cpu-strict 50/50 (test_k2000 runs with the file), no warnings; clang-format 18 and flake8
  clean; shellcheck clean; f21_frozen_check PASS on the commit and with a new file in apps/ and
  apps/CMakeLists.txt changed, FAIL with apps/sbmc_run.cpp changed or a change in src/.

## [F20-R6b] - 2026-12-19

### Fixed

- test_sbmc_e10 ignores the two diagnostic lines that the sitecustomize of the Kaggle image
  writes to stderr ("Error in sitecustomize; set PYTHONVERBOSE for traceback:" and
  "ModuleNotFoundError: No module named 'wrapt'"), as test_sbmc_campaign,
  test_sbmc_campaign_series, test_sbmc_micro and test_sbmc_tts do since F11-R1. In the Kaggle
  session of F20-R6 it failed in t4-strict, t4 and t4 with MPI and NCCL, the only failure of
  the session; the log was lost with the session, and the failure was reproduced with a
  sitecustomize that writes the same two lines (the original test fails on its check that
  stderr starts with "sbmc_e10: ", the corrected one passes). Correction by cldArchitect.

## [F20-R6] - 2026-12-18

### Added

- Add scripts/kaggle/f20k.sh, one Kaggle session on two Tesla T4 (sm_75) for what has never
  run there. It builds and tests t4-strict and t4 (70 tests each) and t4 with MPI and NCCL
  (78), runs alone the GPU tests of G3b, G4, G5, G6, G7, O1, G8 and G9 and the memcheck of
  G9, runs test_m2 with two processes on two GPUs (M3, MPI and NCCL), the equality of M2 and
  M3 (c1, c2, c4, with and without sign bits) with G2 on dense 3000 and G22 and the memcheck
  of M3, compares per-replica files on T4 (dSB: G2, G4, G9 auto and forced, G7 on K2000; SA:
  C2 and G8 on G22; G1, G3b and G5 against G2 as INFO) and records an INFO timing. The
  summary has one line per step and a final PASS, FAIL or PARTIAL; --smoke runs it on the
  laptop with one GPU and skips the steps that need two.
- Add to README.md the notebook cell of f20k.sh and the commands for the archive and for
  the laptop smoke test.

### Notes

- No GPU, MPI or NCCL in the delivery environment: bash -n and shellcheck -x passed, and
  the script ran with simulated tools (nvidia-smi, mpiexec, cmake, ctest, kaggle_run.sh,
  solvers and tests) for the passing run, the laptop smoke test, one GPU without --smoke,
  a skipped test that is not allowed, exit 77 and a wrong count of a test, a failed
  equality, an exhausted budget, a planted secret, wrong arguments and both interrupts.
  The command lines of the solvers were parsed by sbmc_run built for t4 (nvcc 13.4.92),
  which stopped at the missing device, and C2 with sbmc_g8.py ran on G22 on the CPU. The
  first run on the T4 verifies the counts that the script expects from each test.
- The counts of test_sb_bmma, test_sb_graph, test_sb_ballistic, test_sb_stream, test_sa_gpu
  and test_m2 come from the code of the tests; those of G3b, G4 and G5 are only checked for
  structure (every part passed equal to total, T7 absent). On sm_75 test_sb_tile and, without
  AVX-VNNI, test_sb_vnni are the only skips that the build accepts besides test_sync_from_zip
  and test_k2000. No test needed a change for sm_75.
- The equalities of G1, of the fused G3b and of G5 with G2 are INFO, as in their tests in the
  production presets; the list eq_info at the top of the script makes any of them part of the
  verdict.
- Review by cldArchitect before the commit: outside Kaggle the default output folder is
  ~/sbmc_logs/f20k instead of ./kaggle-out, which is not ignored by git and would have left an
  untracked folder in the tree after the laptop smoke test. The exact summary lines expected on
  sm_75 agree with the laptop logs (sm_89) and the code of the tests: test_sb_graph 297/33/33
  without the four G3 and G3c grids and the eight TF32 and BF16 grids gives 189/21/21;
  test_sb_ballistic halves T3S, T3R, EVAL, DET and CHK without TF32 and BF16; test_sb_bmma
  208 with four tiles gives 108 with the two k128 tiles; test_sb_stream, test_sa_gpu and
  test_m2 (ERR 3/3 with two processes, as in the Kaggle sessions of phase 16) do not depend
  on the architecture. bash -n and shellcheck -x clean.

## [F20-R5] - 2026-12-16

### Added

- Add G9, a one-bit dSB product using binary Tensor Core XOR and popcount. Share G4
  packing, diagonal correction and matrix layout. Tune 64x32 and 128x64 blocks for
  m8n8k128 and, on loaded sm_80 or newer code, m16n8k256. Support forced tiles.
- Add bmma and bmma256 compute roofs with eight independent accumulators per warp.
  The latter records SKIP with a reason when the loaded code predates sm_80.
- Add field and solver tests, replica comparisons, timing analysis and f20r5.sh for
  laptop validation, resource inspection, sanitizer checks and local measurements.

### Changed

- Accept g9 in sbmc_run and dSB campaigns. Keep CSV schemas unchanged. Match each
  timing file to the measured calls in its stderr log, excluding warm-up calls.

### Notes

- The delivery measured dense 40000, beyond the 32768 limits of the spectrum
  estimator and of G2, with dt=1.25 for G4 and G9 and no G2 point. The review
  replaced it with dense 32000 (see below).
- Both CPU presets passed 49 tests and skipped test_sb_vnni on a host without AVX-VNNI.
  Host emulation checked 32 fragment blocks. A separate CPU harness compared all four
  kernel bodies against direct signed products in 12 cases. Script tests used simulated
  tools. CUDA compilation, device equality, SASS, sanitizer and timings remain unverified.
- Review by cldArchitect before the commit (nvcc 13.4.92, no GPU): the availability of
  m16n8k256 is the level of the loaded code, min(binaryVersion, ptxVersion) of the k256
  kernel (sb_bmma_loaded_version; also for bmma256 in sbmc_bench): compute_75 PTX
  JIT-compiled on an sm_89 device reports binaryVersion 89 but was compiled without
  m16n8k256, and binaryVersion alone would have offered k256 there. test_sb_bmma also
  runs n 513 (a second stage with four words) outside the quick mode (208 comparisons)
  and prints sass and ptx per tile. f20r5.sh: dense 32000 instead of 40000, so G2, G4
  and G9 all run with dt auto and the fallback is gone; the EQ on dense 3001 uses R 1001,
  not a multiple of 8 (R 1000 is: the error was in the command). clang-format 18 on
  sbmc_bench.cpp, sbmc_run.cpp, compute.cu, sb_bmma.cu, sb_bmma.hpp, sb_bmma_host.cpp
  and test_sb_bmma.cu. SASS of test_sb_bmma: BMMA.88128.XOR.POPC on sm_75 and sm_89,
  BMMA.168256.XOR.POPC only on sm_89 (the sm_75 k256 kernels are empty, 4 registers);
  no stack or local memory; registers on sm_89 67, 126, 70, 115 (k128_64x32,
  k128_128x64, k256_64x32, k256_128x64), on sm_75 91 and 142 for k128.

## [F20-R4] - 2026-12-15

### Added

- Add C4 for dense INT8 dSB. Check compiler and CPU support for AVX-VNNI. Pack 32
  replicas in groups of four spins and subtract precomputed row sums after VPDPBUSD.
  Reuse C1 initialization, updates, energy, best-state selection and final checks.
- Add kernel and solver comparisons, replica equality checks and a C1/C4 timing summary
  with a speedup plot. Add scripts/laptop/f20r4.sh for validation and measurements.

### Changed

- Accept c4 in sbmc_run and dSB campaigns. Keep the existing CSV schemas.

### Notes

- Both CPU presets passed 48 tests with one skip each. On this host without AVX-VNNI,
  test_sb_vnni checked preconditions and returned 77. External scalar emulation passed
  65 row checks and 450 C1 comparisons per preset, including both accumulator widths.
  All 64 replicas matched for K2000 and dense 3001 in both presets under emulation.
- Tested the laptop script with simulated tools. Native AVX-VNNI execution, CUDA,
  Windows builds and performance measurements still require validation.
- Review by cldArchitect before the commit, on a host with AVX-VNNI (Xeon, 2 cores):
  C4 takes the rows in pairs (vnni_rows2, one pass over u for two rows, eight
  accumulators; vnni_row for the last row of an odd n): the kernel goes from about 190
  to 330 Gop/s, C4 from 2.2-2.3 to 2.6-3.0 times C1 on one thread (dense 2000 and 5000,
  R 64); three or four rows gave no more. test_sb_vnni also checks the pair kernel
  against the C1 reference. sbmc_run reports the library errors of c4 with exit 1, as
  for c1 and every other variant (the delivery made them usage errors, exit 2);
  test_sbmc_run checks c4 with --replicas 0 and on a sparse instance among the exit-1
  cases and clears the C4 outputs at start (a second ctest run failed on appended rows).
  clang-format 18 on sbmc_run.cpp, sb_openmp.cpp, sb_vnni.cpp and test_sb_vnni.cpp.
  Native results: test_sb_vnni PASS (65 rows, 450 comparisons, 76918 assertions) in cpu
  and cpu-strict; c1 and c4 equal on all 64 replicas for dense 3001 (M 100) and for a
  complete +-1 graph of 2000 nodes like K2000 (M 200). cpu-strict and cpu 49 tests
  (test_k2000 skipped: no data here), cuda-strict and cuda 71, a CUDA build with MPI
  and NCCL 79 registered, all without warnings; GPU tests skipped (no GPU).

## [F20-R3] - 2026-12-14

### Added

- Add M3 to sbmc_multi for G2 with MPI or NCCL. Split replicas into equal blocks with
  --replica-blocks and optionally exchange one bit per sign with --sign-bits. Reuse G4
  packing, restore zero padding on unpack and retain the M2 path for one unpacked block.
- Use CUDA events to order the compute and communication streams. Enqueue the next product
  before the current exchange, including across step boundaries. Report the sum of exchange
  intervals as comm_ms, which can overlap computation. Keep both CSV schemas unchanged.
- Extend test_m2 and the Python CLI test. Add scripts/laptop/f20r3.sh for local builds,
  equality checks, shared-GPU timings and memcheck.

### Changed

- Choose two warps automatically for dense G8 with at most 2048 spins and at most
  2048 replicas. Use one warp for larger batches at that size. Keep the existing rule
  above 2048 spins and preserve explicit overrides.

### Notes

- CPU and CPU-strict passed 47/47 each. Host checks covered packing, padding, stream order
  and G8 planning. With emulated GPU operations, MPI passed the M3 comparisons against
  G2 at one, two and three ranks. The laptop script was also tested with simulated tools.
- CUDA compilation, device equality, NCCL communication, overlap and sanitizer results
  still require hardware validation. No scaling measurements in this delivery.
- Review by cldArchitect before the commit: clang-format 18 on m2.cpp, m2.cu, m2.hpp,
  sbmc_multi.cpp and test_m2.cpp (layout only); f20r3.sh checks the NCCL files with an if
  statement (shellcheck SC2015). cpu-strict and cpu 47/47, cuda-strict and cuda 69/69, a
  CUDA build with MPI and NCCL (77 tests registered), all without warnings; test_m2 host
  parts 8/8 with one and two MPI ranks; device parts need a GPU.

## [F20-R2] - 2026-12-14

### Added

- Add portable tests of packed field updates, CSR prefetch correction, row uniqueness,
  accumulator boundaries and dense padding. Extend CUDA comparisons against C2.
- Add f20r2.sh with resumable series, prior-run comparisons and a measured recommendation
  for K2000 warps. Keep the automatic rule unchanged pending hardware measurements.

### Changed

- Use INT8 fields for row norms up to 127. Pipeline CSR proposals, load neighbors in groups
  of eight and stage threshold rows of at most 1024 entries in shared memory. During replay,
  share a row only between lanes replaying the same sweep.
- Generate 128 acceptance words per warp at a time. Update four dense INT16 fields per
  thread with independent halfword sums. Pad shared columns to a multiple of four.
- Discover SA series by solver and batch size. Report per-replica speedups, compare optional
  prior runs and plot TTS99 and speedups. Keep the solver CSV schemas and public API intact.
- Expect 8-bit fields for G1 and 16-bit fields for the 257-spin dense case in the CLI test.

### Notes

- CPU and CPU-strict passed 47/47 each. CUDA and T4 registrations remain 69 and 66,
  or 77 and 74 with MPI and NCCL. Host emulation matched the reference and C2 for 31 cases.
- Laptop workflow tested with simulated tools. CUDA compilation, device tests, sanitizer,
  performance measurements and clang-format 18 were unavailable here.
- Review by cldArchitect before the commit: clang-format 18 on three C++ files (layout only);
  the neighbor group arrays of sa_neighbors are value-initialized, because GCC reported
  -Wmaybe-uninitialized in the host build of test_sa_gpu (cuda-strict). cpu-strict and cpu
  47/47, cuda-strict and cuda 69/69, no warnings; test_sa_gpu H 27/27 without a GPU; no
  local memory in the kernels (evolve_thread 94-118 registers, evolve_block 56-64).

## [F20-R1] - 2026-12-14

### Added

- G8 simulated annealing with one thread per replica on CSR rows or one block on dense
  INT8 rows. Use host acceptance thresholds, device Philox streams and best-sweep replay.
- Add host emulation, CUDA equivalence and repeatability checks, global replica comparisons,
  E2-level TTS99 summaries and a resumable laptop validation and measurement script.

### Changed

- Accept SA variant g8 in sbmc_run and the campaign runner. Report the layout and memory
  plan on stderr and expose --sa-warps for dense rows. Keep both CSV schemas unchanged.

### Notes

- CPU and CPU-strict passed 47/47 each. The CUDA and T4 test registrations count 69 and 66,
  or 77 and 74 with MPI and NCCL. Host emulation passed. The laptop script used mock tools.
- CUDA builds, device execution, compute-sanitizer, laptop timings and clang-format 18
  were unavailable here. The automatic warp count remains provisional pending the scan.
- Review by cldArchitect before the commit: clang-format 18 on four C++ files (layout only);
  with g8, --cuda-graph now reports "--cuda-graph is not available with g8" (as o1) instead of
  "--cuda-graph requires a GPU variant". cpu-strict and cpu 47/47, cuda-strict 69/69 and cuda
  69 tests, no warnings; registered T4 66, CUDA/T4 with MPI and NCCL 77/74; test_sa_gpu H 12/12
  without a GPU.

## [F19-R2] - 2026-12-14

### Added

- E12 laptop campaign with per-configuration recovery, memory skips and exact comparisons
  of best and mean cuts. Estimate the transfer crossover and report panel and residency costs.
- Synthetic analysis tests and a bitwise comparison of G4 and O1 on 40,000 dense spins.

### Changed

- Warm up the first O1 candidate on panel zero before tuning, within the preparation time.
- Let G4 build dense matrices in panels and check cuts directly, removing the 32,768-spin
  dense limit. Separate row ownership from the optional product shape check.

### Notes

- CPU and CPU-strict passed 46/46 each. Expected counts for CUDA and T4 are 67 and 64,
  or 75 and 72 with MPI and NCCL. The laptop workflow was tested with simulated tools.
- CUDA builds, device tests, compute-sanitizer and E12 hardware measurements were not run here.

## [F19-R1] - 2026-12-14

### Added

- O1 for discrete SB. Keep a prefix of INT8 row panels on the GPU and stream the rest
  from pinned memory through two or three slots. Reuse the G2 updates and INT32 field.
- A standalone pinned memory probe for allocation capacity and isolated and concurrent
  H2D and INT8 GEMM throughput. Keep the six rows in micro schema 1.
- Host plan tests, bitwise G2 comparisons, a large sampled field check and laptop validation.

### Changed

- Allow a product to own its rows and check its field span. O1 validates dense cuts directly.
- Expose o1 placement and isolated panel timings in the API and sbmc_run reports.
  Keep existing products, kernels, CSV schemas and the sbmc_bench all selection unchanged.

### Notes

- CPU and CPU-strict passed 45/45 each. Expected counts are 66 for CUDA and 63 for T4,
  or 74 and 71 with MPI and NCCL. The host FIFO emulation and simulated laptop checks passed.
- No CUDA toolkit, GPU or clang-format here. CUDA, T4 and multi-GPU builds, hardware tests,
  compute-sanitizer, pinned capacity and throughput measurements remain unverified.

## [F18-R3] - 2026-12-14

### Added

- G7, opt-in full-run CUDA Graph capture for G1-G6. Report node count and graph setup time.
- Bitwise result comparisons, final-state, repeatability and CLI tests, and synthetic E10 tests.
- Resumable laptop validation and E10 measurements on seven G-set instances. Plot direct and
  graph times per step and report speedup separately from the graph setup cost per step.

### Changed

- Share the step loop and final evaluation between direct execution and capture. Instantiate
  during preparation, launch once during the run, and keep final checks outside the graph.
- Require zero trace steps during capture. Reserve 32 MiB for cuBLAS only for G1 with graphs.
- Accept --cuda-graph for GPU variants of sbmc_run. Add one stderr report per captured call.
  Keep the existing CSV schemas and direct execution by default.

### Notes

- CPU and CPU-strict passed 45/45 each. Expected counts for CUDA and T4 are 65 and 62,
  or 73 and 70 with MPI and NCCL. CUDA builds, GPU tests, memcheck and hardware timings
  were not run here. The laptop workflow was exercised with simulated tools.
- G5 tests use an explicit graph with the dense couplings. E10 fixes G6-FP16 to one Lt
  candidate because separate processes do not share the tuned algorithm cache.
- Review (cldArchitect): the seven E10 instances are read from data/gset, where they are
  committed (the data/raw/gset path in F18-C3 was wrong); clang-format 18 on two files;
  sbmc_e10.py docstring describes e10.csv, e10_summary.csv and the stdout lines.

## [F18-R2] - 2026-12-13

### Added

- E8 FP32 tuning on G23, G58 and G60 and four precision campaigns on G22, G63 and G55.
  Evaluate signs every 50 steps and at the end, about 2% more products. Use final-only
  evaluation for dense step timings.
- E8 analysis of Wilson and bootstrap intervals, Newcombe differences, TTS99 ratios,
  best-cut distributions, transferred settings and padded dense throughput.
- Optional CPU comparison of final cuts with simulated-bifurcation, default and scaled
  pressure schedules, installed by scripts/setup_python.sh --sbref.
- Resumable laptop validation in scripts/laptop/f18r2.sh and synthetic analysis tests.

### Changed

- Allow bSB on C1 or G6 in the campaign runner. Require eval_every on the method for
  grids, stages and selections. Extend E2 tuning plots and selection to bSB.

### Notes

- Expected tests: CPU 44, CUDA 63, T4 60, CUDA/T4 with MPI and NCCL 71/68.
- Both CPU presets passed. Dry runs, synthetic schema-2 analyses and simulated laptop
  runs covered interruption and resume. No CUDA builds, GPU measurements or actual
  PyTorch and simulated-bifurcation runs were possible in the execution environment.
- Review by cldArchitect before the commit: sbmc_sbref.py run for real with torch 2.15.0 and
  simulated-bifurcation 2.0.0 (C1 on G1 and G11, R 256, M 1000; the two settings coincide at
  M = 1000) and test_sbmc_sbref with torch PASS; full docstrings of sbmc_sbref.py and
  sbmc_e8.py; sbmc_e8.py leaves out, with a line on stdout, an evaluation instance whose tuning
  instance has no selection instead of stopping. Tests registered: 44 cpu (all PASS), 63 cuda,
  60 t4, 71 and 68 with MPI and NCCL.

## [F18-R1] - 2026-12-13

### Added

- G6 ballistic GPU solver with cuBLASLt FP32, TF32, FP16 and BF16 fields, FP32 state,
  separate exact sign evaluations and a device check. Cache the first tuned algorithm
  per precision, device, shape and candidate counts within a process.
- Four g6-* variants of sbmc_run, solver and CLI tests, and scripts/laptop/f18r1.sh for
  clean builds, regressions, sanitizers, isolated large products, statistics and timings.

### Changed

- Extend the shared engine with a compile-time bSB path. Keep the dSB kernels and CSV
  schemas unchanged. Reject single-GPU G2 matrices over INT32_MAX bytes before upload
  and direct large graphs to panelled M2.

### Notes

- Registered tests expected: CPU 42, CUDA 61, T4 58, CUDA/T4 with MPI and NCCL 69/66.
- Both CPU presets passed. Host stand-ins passed the requested FP32 comparison with C0.
  In an extra OpenBLAS simulation, the dense FP16 and BF16 traces exceeded 1e-4. With
  double accumulation of those products both passed. Keep the original GPU test threshold.
- No CUDA toolkit, GPU or clang-format here. CUDA, T4 and MPI/NCCL builds, real GPU
  tests, Compute Sanitizer and laptop measurements remain for hardware validation.
- Review by cldArchitect before the commit: TR of test_sb_ballistic checks FP16 and BF16 with
  one host step from every state of the GPU trace (rounded operand, double dot product, C0's
  update, 1e-5), because a multi-step reference with rounded operands drifts by one unit in the
  last place of the operand; FP32 keeps the 20 steps against C0 (1e-4) and adds the same
  one-step check. clang-format 18 on five files (layout only). Builds without warnings:
  cpu-strict and cpu 42, cuda-strict and cuda 61, t4 58, t4 with MPI and NCCL 66 tests
  (cuda with MPI and NCCL configured: 69); without a GPU test_sb_ballistic gives H 9/9, then 77.

## [F16-R4] - 2026-12-13

### Fixed

- Split M2 INT8 products into row panels by default. On two T4s, cuBLASLt tuning failed
  with illegal addresses for local J spans above 2^31 bytes. Limit the A span to a 1 GiB
  budget with a minimum of 128 rows and check the INT32 field extent before communication.
- Accept a skipped test_sb_tile when no visible GPU has compute capability 8.9.
- Write E11 CSVs with LF endings and preserve support for logs without panel metadata.

### Added

- M2-only --panel-bytes (zero disables splitting for diagnostics), per-rank panel and
  remainder reports, rank-zero panel dimensions in E11 summaries and panel T9 cases.
- Laptop validation in scripts/laptop/f16r4.sh with a 48000-spin reproduction attempt,
  memory checks and an exact comparison of NCCL and MPI replica results.

### Notes

- Counts unchanged: CPU 42, CUDA 60, T4 57, CUDA/T4 with MPI and NCCL 68/65.
- Both CPU presets passed. MPI tests used host emulation of GPU operations. Laptop and
  Kaggle scripts were simulated. CUDA builds, real GPU runs, NCCL and memcheck remain
  unverified. Single-GPU G2 is unchanged and may have the same large-span limitation.
- Review by cldArchitect before the commit: clang-format 18 on m2.cpp and test_m2.cpp (form
  only); CUDA, CUDA-strict, T4 and T4-strict builds with MPI and NCCL without warnings,
  42, 60, 57, 68 and 65 tests registered; host emulation of the panelled product equal to
  the full product for 1-3 ranks; E11 analysis of the first Kaggle session unchanged.

## [F16-R3] - 2026-12-12

### Added

- Kaggle session for two T4 GPUs with M1 and M2 checks, NCCL transport reporting,
  optional all_gather_perf, E11 measurements, telemetry and a laptop smoke mode.
- E11 analysis and CPU regression test for scaling, communication, capacity and telemetry.
  Incomplete comparisons are reported without discarding other measurements.

### Notes

- Expected test counts: CPU 42, CUDA 60, T4 57, CUDA/T4 with MPI and NCCL 68/65.
- CPU and CPU-strict passed. Session checks used simulated commands and real Python analysis.
  Real CUDA builds, GPU smoke, Kaggle, NCCL, nccl-tests and memcheck remain unverified.
- Review by cldArchitect before the commit: the session workspace (second clone, toolkit and
  build trees) moved from the output folder to a temporary folder, since /kaggle/working is
  limited to 20 GB and archived; 42, 60, 57, 68 and 65 tests registered.

## [F16-R2] - 2026-12-12

### Added

- M2 splits padded rows of G2 across MPI ranks, accumulates INT8 block products in INT32
  and exchanges signs and energy sums using staged MPI or in-place NCCL collectives.
- Toolkit venv setup for nvidia-nccl-cu13, M2 layout, field, T9 and recovery tests, and
  laptop validation with memcheck and replica comparisons against G2.

### Changed

- sbmc_multi accepts --mode m2 and --exchange, reports NCCL availability and records the
  maximum per-rank exchange time during the steps and final evaluation in t_comm_ms.
- The MPI extension can link NCCL from the toolkit venv. M1 and the CSV schemas are unchanged.

### Notes

- Expected test counts: CPU 41, CUDA 59, T4 56, CUDA/T4 with MPI 66/63, with MPI and NCCL 67/64.
- CPU and CPU-strict passed. Host emulation used real MPI with stand-ins for GPU operations.
  CUDA and NCCL compilation, GPU execution, Compute Sanitizer and clang-format 18 remain
  for integration. The laptop uses NCCL with one rank and staged MPI with up to three ranks.
- Review by cldArchitect before the commit: clang-format 18 on six C++ files (layout only).
  Built with Open MPI 4.1.6 and NCCL 2.28.9 from nvidia-nccl-cu13: 41, 59, 56, 66, 63, 67 and
  64 tests, no warnings; the M2 init kernel has no stack or local memory.

## [F16-R1] - 2026-12-12

### Added

- Opt-in MPI with sbmc_multi and M1, which distributes globally indexed replicas across ranks
  and gathers results and GPU reports on rank zero.
- Asynchronous dense INT8 matrix generation on the GPU with the same Philox words as the host.
- T9, generator and CLI tests, and a laptop script for single-GPU MPI validation and memcheck.

### Changed

- CUDA builds include the dense generator. MPI applications use the existing result schemas.

### Notes

- Registered tests: 41 CPU, 59 CUDA, 56 T4, 63 CUDA with MPI, and 60 T4 with MPI.
- CUDA builds, device execution, Compute Sanitizer and clang-format 18 await integration.
- Review by cldArchitect before the commit: the library target is `sbmc_multi_lib` (alias
  `sbmc::multi`), since the executable is `sbmc_multi` and CMake rejects two targets with one
  name (error of the F16-C1 specification, which named both `sbmc_multi`); `tts99_ms` stays
  empty in the rows of sbmc_multi, as in sbmc_run; header comments for sbmc_multi, M1 and the
  generator; clang-format 18. Built with Open MPI 4.1.6: 41, 59, 56, 63 and 60 tests, no
  warnings.

## [F15-R2b] - 2026-12-12

### Fixed

- The TTS analysis of G5 compared every level with the SA configuration that E2 chose at its own
  level; on G77 E2 chose SA at 995 per mille, so the 990 row used a slow SA configuration.
  `g5_tts.csv` now records the selection levels (`dsb_level`, `sa_level`) and, at every level,
  the best SA configuration of the E2 grid (`sa_best_*`, `ratio_sa_best_g5`); the plot shows
  each instance at its dSB level against that best SA. Error of the F15-C2 specification,
  corrected by cldArchitect; the measurements are unchanged.

## [F15-R2] - 2026-12-12

### Added

- E7 measures the G5/G2 crossover on nested sparse graphs, dense controls and real instances.
  The laptop campaign records its stopping decisions, GPU ceilings and eight Nsight profiles.
- G5 and G2 run the selected E2 dSB configurations on G23, G58, G60 and G77.
  The analysis reports trajectory agreement, TTS99 and Wilson intervals against E2 SA.

### Changed

- Campaign manifests accept G5 for dSB.
- Moved descriptor ownership to the shared GPU resources header for the solver and benchmarks.

### Notes

- Registered tests: 41 CPU, 58 CUDA and 55 T4. CUDA builds, GPU measurements and hardware
  profiling require the laptop environment. Clang-format 18 is applied during integration.

## [F15-R1b] - 2026-12-12

### Fixed

- The G5 trajectory tests used `weighted_isolated_13.rudy`, whose weights reach 2^31 - 1 and are
  rejected by the INT8 precondition of G5 (and G2); the exception also skipped the remaining EQ,
  T7 and INV checks. The case is replaced by a graph with |w| in [1, 127] and a diluted graph
  with isolated nodes, and each case runs in its own guard. Error of the F15-C1 specification,
  corrected by cldArchitect.

## [F15-R1] - 2026-12-12

### Added

- G5 computes exact INT8 sparse fields in padded CSR with INT32 accumulation. The row-major
  solver batches contiguous replicas and selects a cuSPARSE SpMM algorithm during preparation.
- Generate nested diluted spin glasses with `--sparse N --density P --instance-seed S`.
  Run G5 with `--variant g5` and optionally force an algorithm with `--spmm-alg alg1|alg2|alg3`.
- Core, CLI and GPU tests cover the generator, CSR, field and trajectory checks. The laptop
  procedure measures G5 and G2 and runs the standalone tests and Compute Sanitizer.

### Changed

- Documented the WMMA analysis inputs and outputs, tested malformed inputs and checked the
  alignment constraints for panel configurations at compile time.

### Notes

- CPU and strict CPU each pass 40 tests. CUDA and T4 have 57 and 54 registered tests,
  respectively. CUDA builds, device execution and sanitizers await a CUDA toolkit and hardware.

## [F14-R2] - 2026-12-08

### Added

- Five WMMA panel layouts stage 16-byte K slices without the odd-fragment padding copy.
- The laptop campaign measures both WMMA variants, all ten configurations and 29 Nsight
  profiles. Its analysis compares G2 in the same run and G3/G3c in the F13-R5 baseline.

### Changed

- sbmc_run accepts g3b and g3bc with automatic or forced WMMA selection. Its call reports
  name the chosen configuration. GPU tests cover both shared layouts and both update paths.

### Notes

- CTest counts are 39 for CPU, 55 for CUDA and 52 for T4. Both CPU presets passed locally.
- CUDA builds, device tests, SASS equivalence, resource usage, hardware profiling and the
  80-minute laptop estimate need verification on the target. clang-format 18 was not run.

## [F14-R1] - 2026-12-07

### Added

- G3b and G3bc use the same classic CUDA INT8 WMMA product with INT32 accumulators.
  G3b updates dSB in the product kernel. G3bc passes its field to the existing SIMT step.
  Five shapes, common to sm_75 and sm_89, use up to 62,208 bytes of dynamic shared memory.
- A GPU test covers the integer field, a step against the SIMT kernel, strict C0 trajectories,
  G2 equivalence, tuning and replica invariants. The laptop script runs clean builds, memcheck
  and a bounded racecheck sample of both kernels of each shape.

### Changed

- The common engine exposes the WMMA entry point and the public options for fusion and tuning.
  The GPU library and test build include WMMA in all CUDA presets.

### Notes

- Registered test counts: CPU 38, CUDA 54, T4 51. CPU and CPU-strict passed all 38 tests here.
  CUDA compilation, device tests, sanitizer findings and SASS resource usage await the laptop
  toolchain. The ten-minute limit applies to the five filtered racecheck runs together.

## [F13-R5] - 2026-12-07

Phase 13, one targeted attempt at optimizing G3 (D11, option b): deeper tiles, compiler hints and
a grouped order of the blocks, chosen by the tuning and measured in the campaign f13r5 against
f13r2.

### Added

- `kSbTileConfigs` (`src/gpu/sb_tile.hpp`) has the fields `occupancy` (0: no hint), `warps` (4: no
  hint, or 8), `latency` (0: no hint, or 1-10) and `group` (1: the order of F13-R1, or a power of
  2), with static_asserts on every field and on distinct names, and eight more entries after the
  three of F13-R1 (indices 0-2 unchanged): `64x64x64w8`, `64x64x128w8`, `128x64x64w8`,
  `128x64x128w8`, `64x64x128w8o2` (occupancy 2), `64x64x32w8`, `64x64x128w8l8` (latency 8 on the
  loads of J and of the signs in the K loop) and `64x64x128w8g8` (group 8). All of them use 8
  worker warps: with 4, the step kernel of every 64x64x128 and 128-row variant used the stack.
- `sb_tile_block` (constexpr, shared by the kernels and the host emulation): the linear block
  index `b = x + X (y + Y z)` to (row tile, replica tile), in groups of G row tiles (the last one
  may be shorter), the row varying fastest inside a group; G = 1 is the order of F13-R1. The
  launch grid is unchanged.
- `sbmc_g3.py analyze --prefix P` (default `f13r2`) and `--baseline CSV` (one GAIN line per
  instance: t of the baseline / t of this campaign for g2, g3c and g3 at R 1, 64 and 2048); the
  series `cfg_<name>` of Nsight Compute (the model of g3) with one `NCU cfg` line per instance
  and R.
- `scripts/laptop/f13r5.sh`: the campaign f13r5 (builds, equalities, memcheck of g3 and g3c,
  racecheck per configuration, roofs, steps on dense_n8000_s1 and dense_n20000_s1, the 11 forced
  configurations at R 1, 16, 256 and 2048, 28 profiles of Nsight Compute in two passes limited to
  the window of step m = 1, the analysis against f13r2); estimated duration 70 minutes.

### Changed

- `sb_tile_field_kernel` and `sb_tile_step_kernel` are templates on the configuration index; they
  read the tile shape, the hints and the group from the table, and the dispatch covers the table
  through an integer sequence. The K loop (only the accumulator) and the epilogue are unchanged.
  A hint whose value means "none" is not generated (value 0, warning 20368 suppressed for these
  declarations only).
- The tuning of g3 and g3c measures the 11 configurations; `--tile-config` accepts the 11 names
  (help and usage list them from the table).
- `test_sb_tile.cu`: the table check covers the 11 entries and the names, a host test of the block
  order (12 grids, last group partial, replica tiles folded on z), exact T3 of the configurations
  3-10 on random_1031 (R 1 and 65) and G1 (R 33), and EQ bit for bit with G2 for every forced
  configuration of G3 and G3c. `test_sbmc_run.py` and `test_sbmc_run_gpu.py` read the names from
  `src/gpu/sb_tile.hpp` (the GPU test forces all 11); `test_sbmc_g3.py` covers `--prefix`, a
  partial table, the `cfg_` profiles and `--baseline`.
- `sbmc_g3.py`: `g3_configs.csv` has a column `t_<name>_us` per configuration present in
  `--configs`, in the order of the table; `analysis.txt` has at most 22 lines;
  `configs_vs_r.png` shows the hinted variants against their base.

### Notes

- Every hint reaches the compiler (Tile IR and cuobjdump of the sm_89 build): warps 8 gives 256
  threads per block and fewer registers and shared bytes; occupancy 2 limits the field kernel to
  128 registers; latency 8 marks the two loads of the K loop and changes the unrolling. No Tile
  kernel uses stack or local memory, and all fit in 99 KiB of shared memory.
- With `--prefix f13r2` the analysis of results/f13/r2 gives the same outputs as before.
- Tests unchanged: 38 CPU, 53 CUDA and 50 T4.

## [F13-R4] - 2026-12-07

Phase 13, fix of the G3 analysis on the real data of the first F13-R2 campaign.

### Fixed

- `python/sbmc_g3.py`: the time unit accepts the labels of Nsight Compute 2026.2 (`ns`, `us`,
  `ms`, `s`) besides the long ones.
- `base_name` takes the last C identifier left after removing the trailing parameter list and
  template arguments, so it reads the real kernel names (truncated `unnamed>::` namespaces,
  names without `void`, Tile kernels with template arguments).

### Changed

- `g3_ncu.csv` has `reads_model` (bytes_model without the written part) and
  `reread_l2 = l2_read_bytes / reads_model` after `reread`, in the step_total rows; the NCU
  lines of `analysis.txt` show `reread_l2` and `dram_l2 = dram_read_bytes / l2_read_bytes`
  (`reread` without the L2 column); `plots/ncu_bytes.png` compares the L2 reads with
  `reads_model`, with the DRAM counters beside them.

### Notes

- Checked on the results of the F13-R2 campaign: the analysis exits with 0. The DRAM counters
  of the laptop count about a third of the bytes (g2 R 1: 135.8 MB of DRAM reads against 407.6 MB
  of L2 reads for a step that reads J once, 404 MB), so the L2 reads are the reference.
- Tests unchanged: 38 CPU, 53 CUDA and 50 T4.

## [F13-R3] - 2026-12-07

Phase 13, fix of F13-R2: the metric names of Nsight Compute 2026.2.

### Fixed

- `scripts/laptop/f13r2.sh` and `python/sbmc_g3.py` read dram_pct from
  `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` (Nsight Compute 2026.2 has no
  `dram__throughput` column in the raw page; the smoke test of F13-R2 stopped on it). The script
  asks explicitly with `--metrics` for every metric read by the analysis, also
  `sm__throughput.avg.pct_of_peak_sustained_elapsed` and the L2 read sectors
  `lts__t_sectors_op_read.sum`, which the smoke test now requires and which fill
  `l2_read_bytes` (32 bytes per sector; still optional in the analysis).
  `tests/python/test_sbmc_g3.py` uses the new names, with and without the L2 column.

### Notes

- No change to sbmc_run, its tests, the sources or the CSV columns. Tests unchanged: 38 CPU,
  53 CUDA and 50 T4.

## [F13-R2] - 2026-12-07

Phase 13, part 2: G3 and G3c in sbmc_run, their measurement against G2 as a function of R and
the profiles of Nsight Compute.

### Added

- `sbmc_run --variant g3|g3c` (`run_sb_gpu_tile` with `tile_fused` true and false) with
  `--tile-config auto|64x64x32|64x32x32|32x32x32` (names read from `kSbTileConfigs`); one stderr
  line per call, `sbmc_run: <g3|g3c> call=<k> replicas=<R> product=<tile_fused|tile_int8>
  candidates=<c> chosen=<i> tuning_ms=<t> algorithm=<shape>`. Rows as G4, no new columns.
- `python/sbmc_g3.py analyze`: step times and traffic model of G2, G3c and G3
  (`P^2 + 27 Q`, `P^2 + 27 Q`, `P^2 + 22 Q`), fusion and Tile-product speed-ups, crossovers,
  forced tile shapes against the automatic choice, roofs, and the step m = 1 of every profile of
  the raw page of Nsight Compute (roles, DRAM traffic, time-weighted SM and DRAM percentages,
  reread against the model); six plots and `analysis.txt`.
- `tests/python/test_sbmc_g3.py` (label python, every build) and `scripts/laptop/f13r2.sh`
  (power and compute capability, builds, an ncu smoke test, equalities, sanitizers, roofs, the
  measurement, ten profiles, the analysis).

### Changed

- `sbmc_run`: `--device`, `--no-telemetry`, `--gpu-check` and `--threads` accept g3 and g3c
  (their messages name them); `--tile-config` is g3 and g3c only. In a CUDA build without the
  Tile kernels (t4 presets) g3 and g3c reach the solver and fail with precondition (h0), exit 1.
- `test_sbmc_run.py` checks the new command-line errors; `test_sbmc_run_gpu.py` runs every G4
  check also on G3 and G3c (G3c equals G2 in every build, G3 with `--strict-fp 1`; forced tile
  shapes), or checks the (h0) error and skips them when the binary has no Tile kernels.

### Notes

- No kernel, solver, CSV schema or bench change. The test counts become 38 CPU, 53 CUDA and
  50 T4.

## [F13-R1] - 2026-12-06

Phase 13, part 1: add G3, dSB on the GPU with CUDA Tile C++ (fused product and update), and the
Tile product alone (variant (c)).

### Added

- `run_sb_gpu_tile`: the shared engine with an INT8 `ct::mma` product (int32 accumulator) on
  sm_89. With `tile_fused` (default) one Tile kernel per step computes the field tile and runs
  the step epilogue on it (energy term with a masked int64 atomic, copy of the best signs,
  `sb_update`, new signs); with `tile_fused = false` only the product is in Tile and the engine
  kernels update. `tile_config` forces one of three tile shapes (64x64x32, 64x32x32,
  32x32x32), otherwise chosen in preparation by a measurement.
- `src/gpu/sb_tile.hpp`, `sb_tile.cu` (object library `sbmc_gpu_tile`, sm_89 only,
  `-enable-tile`) and `sb_tile_host.cpp`; `SBMC_WITH_TILE` when 89 is among the CUDA
  architectures (cuda and cuda-strict presets, not t4).
- `tests/gpu/test_sb_tile.cu` (H, T3, T7, EQ, INV) and `scripts/laptop/f13r1.sh`
  (power limit check, builds, tests, compute-sanitizer).

### Changed

- The engine detects at compile time an optional fused step (`prepare_step`, `step`) and the
  optional checks (h0) and (h1) of a product; G1, G2 and G4 provide none of them and keep their
  code paths, messages and results. `SbGpuOptions` gains `tile_fused` and `tile_config`, ignored
  by G1, G2 and G4.

### Notes

- G3 equals C0 and G2 bit for bit in the strict presets; in the production presets the update
  may be contracted differently from the SIMT kernel, so G3 against G2 is informative there.
  Variant (c) equals G2 in every preset. The Tile kernels have no stack and no local memory;
  the fused kernels use 58 to 91 KiB of shared memory. No performance figures yet (F13-C2).
  The test counts become 37 CPU, 52 CUDA and 49 T4.

## [F12-R3] - 2026-12-06

Phase 12, fix of F12-R2: the analysis of E6 no longer rejects the laptop campaign.

### Fixed

- `python/sbmc_g4.py` no longer requires equal `threads` within a group: for G2 and G4 it is
  the host team of the final check, which changes between repetitions with `--gpu-check device`
  (1 to 3 replicas checked). `dt`, `c0` and `steps` are still compared. `test_sbmc_g4.py`
  covers threads 3, 2 and 3 in a group, different steps and threads 0.

## [F12-R2] - 2026-12-05

Phase 12, part 2: G4 in sbmc_run and the E6 campaign, G4 against G2 as a function of R.

### Added

- `sbmc_run --variant g4` with `--bit-encoding auto|1|2` and
  `--bit-config auto|warp_rows|tile_small|tile_large`; one stderr line per call with the
  product, the candidates and the chosen configuration.
- `python/sbmc_g4.py`: step times, traffic model, crossovers with G2, forced configurations
  against the automatic choice, measured roofs and four plots.
- `tests/python/test_sbmc_g4.py` and `scripts/laptop/f12r2.sh` (equality of G4 and G2,
  memcheck, roofs from sbmc_bench bandwidth and compute, E6 measurements and analysis).

### Changed

- `--device`, `--no-telemetry`, `--threads` and `--gpu-check` also accept g4; their messages
  name it. The comment of `SbGpuReport::chosen` covers G1, G2 and G4.
- `test_sbmc_run_gpu.py` runs the G2 checks on G4 as well, plus its options and reports.

### Notes

- No performance figures yet: E6 runs on the laptop. The test counts become 37 CPU, 51 CUDA
  and 48 T4.

## [F12-R1] - 2026-12-05

Phase 12, part 1: add G4, dSB on the GPU with a bit-packed product for +/-1 couplings.

### Added

- `run_sb_gpu_bits`: the shared G1/G2 engine with a XOR/AND/popcount product and the
  `one_bit` and `two_bit` encodings of J, chosen automatically or forced.
- Three field configurations (`warp_rows` for R <= 32, `tile_small`, `tile_large`), timed
  once in preparation; the report names the chosen one.
- `tests/gpu/test_sb_bits.cu` and `scripts/laptop/f12r1.sh` for validation on the laptop.

### Changed

- The engine products own J and validate their options and instance; G1 and G2 results
  are unchanged.

### Notes

- G4 accepts only couplings of +1 or -1; `one_bit` also requires every off-diagonal
  coupling to be nonzero. No performance figures yet. The test counts become 36 CPU,
  50 CUDA and 47 T4.

## [F11-R3] - 2026-12-04

Phase 11, part 3: tune dSB on G2 and SA on C2 for the large E2 instances.

### Added

- `bench/configs/f11_e2.toml`: 270 grid configurations and three dense target stages.
- `scripts/laptop/f11r3.sh`: validate CUDA, run or resume E2, and summarize the analysis.
- Best-known cut records for G23, G58, G60 and G77.

### Changed

- The campaign runner supports dSB on G1 and G2 and allows a grid method to omit instances.
- E2 plots show the solver variants and omit pairs without grid configurations.

### Notes

- The G-set grids have equal configuration counts per method. The synthetic dense grids
  run dSB only (D10). The laptop run uses driver 621.47 and the Performance profile.
- The test counts remain 36 CPU, 49 CUDA and 46 T4.

## [F11-R2] - 2026-12-04

Phase 11, part 2: fix the shared G1/G2 padding and rerun laptop validation.

### Fixed

- G1 and G2 round N_pad up to a multiple of 128 to avoid an out-of-bounds read past J by
  the fourth cuBLASLt heuristic candidate (CUTLASS IMMA 64 x 64 x 32) when N_pad is not a
  multiple of 64.
- Diagnostic runs: n=1031 (N_pad=1056), R=1024, 0 errors with 1–3 candidates and 53 with 4–8;
  n=2000 (N_pad=2016), R=1024, 189 errors; n=1024/1088 or R=33/128 at n=1031, 0 errors.

### Changed

- The laptop script also runs memcheck on strict G2 with eight candidates, R=1024, two steps,
  and dense n=1031 and n=2000. All five sanitizer cases must pass before measurements.
- The script writes results to `results/f11/r2/` and full logs to `~/sbmc_logs/f11r2/`.

### Notes

- Product work scales as N_pad² R. The expected increase is about 25% at n=800 (800 to 896)
  and small at large n (20000 to 20096). These are estimates of work, independent of timings.
- Phase 08 benchmarks still use their own multiple of 32. Test counts stay at 36 CPU,
  49 CUDA and 46 T4.

## [F11-R1] - 2026-12-02

Phase 11, part 1: reduce the final check cost for G1 and G2 and prepare GPU tuning pilots.

### Added

- GPU energy verification for every replica and independent host checks for up to three cuts.
- `--gpu-check device|host` and `scripts/laptop/f11r1.sh` for validation and pilot measurements.

### Changed

- Device verification is the default; host mode preserves the previous direct-cut check.
- Kaggle scripts unset MPLBACKEND; affected Python tests filter two exact sitecustomize lines.

### Notes

- No change to the integration steps, device buffer sizes or CSV schemas.
- Test counts remain 36 CPU, 49 CUDA and 46 T4.

## [F10-R3] - 2026-11-30

Phase 10, part 3 of 3: a single Kaggle session on the two T4s, with builds and tests for sm_75,
G1/G2 measurements on device 0, microbenchmarks, analysis and a downloadable archive. No fallback
for unsupported INT8 products. Test counts remain 36 (CPU), 49 (CUDA) and 46 (T4).

### Added

- `scripts/kaggle/f10k.sh`: session orchestration, budget checks, reports and secret scan.

### Changed

- Clarified the G2 candidate help and the comments in `sbmc_run`, `sb_gpu.hpp` and test CMake.
- Completed the opening paragraphs of the F10-R1 and F10-R2 changelog entries.

## [F10-R2] - 2026-11-30

Phase 10, part 2 of 3: expose G2 in sbmc_run and measure G2 against G1 and C1 on the laptop,
including scaling, candidate tuning and the roofline. The results and replica schemas are
unchanged.

### Added

- `sbmc_run --variant g2` and `--lt-candidates`, with GPU metadata, telemetry and algorithm reports.
- `python/sbmc_g2.py` and synthetic analysis tests: G2/C1/G1, scaling, candidate tuning and
  roofline.
- `scripts/laptop/f10r2.sh`: strict equality, memcheck and the three laptop measurements.

### Changed

- CLI and GPU integration tests; expected test counts: 36 CPU, 49 CUDA, 46 T4.
- Expanded the F10-R1 documentation. Results and replica schemas remain unchanged.

## [F10-R1] - 2026-11-29

Phase 10, part 1 of 3: a common GPU engine for G1 and G2, the INT8 cuBLASLt product with INT32
accumulation and preparation-time tuning, and correctness checks on the laptop.

### Added

- `run_sb_gpu_int8`, `SbGpuReport` and candidate options in the public CUDA-free header.
- `src/gpu/sb_int8.hpp` and `sb_int8_host.cpp`: cuBLASLt TN INT8/INT32 field, exact integer
  accumulation, memory preflight, RAII descriptors and preparation-time algorithm tuning.
- `scripts/laptop/f10r1.sh`: mode checks, builds, tests, memcheck and filtered racecheck.

### Changed

- G1 and G2 share the templated state, kernels, solver loop and final host check; G1 retains SGEMM.
- Extended `test_sb_gpu` with H, T3, strict T7 and invariance for G2, retaining G1 checks.
- GPU CMake sources include G2; test counts unchanged: 35 CPU, 48 CUDA, 45 T4.

### Notes

- G2 requires nonzero graph weights in [-127, 127] and row norm at most INT32_MAX.
- The laptop accepted F10-R1 with clean sanitizer checks; clang-format 18 was applied in the
  subsequent commit `8c394e3`, with no semantic changes.

## [F09-R2] - 2026-11-29

Phase 09, part 2 of 2: expose G1 in `sbmc_run --variant g1`, with device selection,
GPU metadata and run-phase telemetry. Add CLI and GPU integration tests, the G1 measurement
analysis and the laptop procedure for strict equality, memcheck and the two measurements.
Results and replica schemas are unchanged. Expected tests: 35 (CPU), 48 (CUDA), 45 (T4).

## [F09-R1] - 2026-11-29

Phase 09, part 1 of 2: G1, dSB on the GPU in FP32 with the SGEMM of cuBLAS and an update kernel,
column-major, checked with T3 and T7. No change to the CPU solvers, to the applications, to the
benchmarks of phase 08 or to the README; `sbmc_run --variant g1`, the telemetry and the measurement
are part 2. Tests: 34 with `cpu` and `cpu-strict`, 46 with `cuda` and `cuda-strict`, 43 with `t4`
and `t4-strict`.

### Added

- `include/sbmc/sb_gpu.hpp` (public, no CUDA type; implemented in `sbmc_gpu`, only with
  `SBMC_ENABLE_CUDA`): `sbmc::gpu::SbGpuOptions` and `run_sb_gpu_fp32`, dSB only. Every field of
  the result has the meaning of C0 and, in the strict presets, its bits (except threads and
  times); the preconditions (a)-(i) are checked before any large allocation, among them
  L = max_i sum_j |J_ij| <= 2^24, which makes the FP32 product exact, and the device memory
  (`sb_fp32_device_bytes` against `cudaMemGetInfo`); the copies of the outputs are in the check
  time; the current device is restored, also after an exception.
- `src/gpu/sb_fp32.hpp`, `sb_fp32.cu`, `sb_fp32_host.cpp` (in `sbmc_gpu`): N_pad = n rounded up to
  a multiple of 32; `coupling_row_norm_max`, `dense_rows_fp32`, `sb_fp32_device_bytes`;
  `upload_dense_j_fp32` (panels of at most 64 MiB; for a DenseSpinGlass the INT8 rows of the
  final check, so that J is generated once); `field_fp32` (one `cublasSgemm`,
  `CUBLAS_DEFAULT_MATH`, no TF32); the kernels: x0 from `initial_position` on the device, the
  step (energy term per replica with one 64-bit atomic per block, copy of the best signs,
  `sb_update`, new signs in a double buffer), the balance per replica and the copy of the best
  signs, with grids that fold R > 65535 on gridDim.y and int64 indices; the work of one thread
  in `__host__ __device__` functions; the final check with OpenMP on the host.
- Tests: `test_sb_gpu` (gpu). Part H on the host, also without a GPU (exit 77 after it): FP32 rows
  of J, L, the device bytes, the preconditions and their order. With a GPU: T3 (`field_fp32`
  exact on every element), T7 against `run_sb_sequential` bit for bit in the strict presets, and
  in every preset the independence from the split of the replicas, from `check_threads` and from
  `keep_final_state`, the memory precondition without allocating, the times.
- `scripts/laptop/f09r1.sh`: builds and tests from scratch, `test_sb_gpu` alone and the
  compute-sanitizer (memcheck on `cuda-strict` and `cuda`, racecheck on `cuda-strict`) on the
  laptop, with a summary of about 15 lines.

### Changed

- `src/gpu/CMakeLists.txt`: the sources of G1 in `sbmc_gpu`, which now links `sbmc::core` and
  OpenMP; `sbmc_gpu_bench` unchanged.
- `src/core/CMakeLists.txt`: `sb_gpu.hpp` in the header check.
- `tests/CMakeLists.txt`: `test_sb_gpu`, also in the files checked by `test_cuda_rpath`.

### Notes

- `weighted_isolated_13` has L = 4294969294 > 2^24 and is rejected by `run_sb_gpu_fp32`; T7 runs a
  copy whose weights of absolute value 2^31 - 1 become 2^22 - 1 (same edges, signs and isolated
  nodes) and checks the rejection of the original.

## [F08-R3c] - 2026-11-28

### Fixed

- `apps/sbmc_bench.cpp`: absurd `sm_clock_kernel_mhz` (about 1e-11 MHz) on short bandwidth
  points of the laptop (test_sbmc_bench FAIL with `cuda`; 5 rows of 261 at 1 MiB in the CSV of
  F08-R2): in a block one %globaltimer reading was 0, and the 20 us filter kept it. A block is now
  also discarded when a timer reading is 0, when ns_end <= ns_begin, or when its clock is outside
  [100, 5000] MHz (`block_clock`, a pure function on the host); a point with blocks discarded for a
  zero timer or a clock out of range writes one line on stderr. Micro schema 1, the kernels and the
  tests are unchanged; why the timer reads 0 (WSL or driver) is not known.

## [F08-R3b] - 2026-11-28

### Fixed

- `apps/sbmc_bench.cpp`: `sbmc_bench layout` crashed (segmentation fault) at its first product,
  R = 1, on the laptop: with one replica the reference of the last column (r = R - 1 = 0) was
  left empty and the check read beyond it. The reference now computes the two columns
  explicitly (the same column when R = 1), and the check of a column fails, instead of reading
  out of bounds, when the reference has another size.

## [F08-R3] - 2026-11-28

Phase 08, part 3 of 3: the N x R layout microbenchmark (E4, first part), its analysis with rule
U5, and two expectations of `test_gpu_base` fixed after the run of F08-R2 on the laptop. No
change to the solvers, to sbmc_run, to micro schema 1 or to the benchmarks of `sbmc_bench all`.
Tests: 34 with `cpu` and `cpu-strict`, 45 with `cuda` and `cuda-strict`, 42 with `t4` and
`t4-strict`.

### Added

- `src/gpu/bench/layout.hpp`, `layout_kernels.cu`, `layout_products.cpp`, `layout_host.cpp` (in
  `sbmc_gpu_bench`): the column-major and row-major layouts of the N_pad x R matrices, the data
  from Philox, the products of cuBLAS (`sgemm`, `gemmex_int8`), cuBLASLt (`lt_int8`) and cuSPARSE
  (`spmm_fp32`, `spmm_int8` with ALG1, ALG2, ALG3), with the combinations rejected by the library
  kept as a rejection; the dSB update with the reduction per replica (`update_f32`,
  `update_i32`), the tiled transposes (`transpose_s8`, `transpose_i32`) and the packing of the
  signs; the exact host references.
- `apps/sbmc_bench.cpp`: `sbmc_bench layout [--gset DIR] [--components ...]`, one row of the CSV
  layout schema 1 per point (check PASS, FAIL or UNSUPPORTED); `all` unchanged.
- `python/sbmc_micro.py`: `analyze --micro --layout --out`, the measured roofs, the time per step
  of the families dense_fp32, dense_int8, sparse_fp32 and sparse_int8, the verdict of rule U5 and
  the plots (step, ratio, products against the roofs).
- Tests: `test_gpu_layout` (gpu: products, update, transposes and pack against exact references,
  the update bit for bit in the strict presets), `test_sbmc_micro` (python, fake CSV files).
- `scripts/laptop/f08r3.sh`: builds and tests from scratch, compute-sanitizer (memcheck and
  racecheck), three rounds of `sbmc_bench layout` and the analysis on the laptop, with a summary
  of about 20 lines.

### Changed

- `tests/gpu/test_gpu_base.cu`: ERROR_LAUNCH expects the error that the launch leaves
  (`cudaPeekAtLastError`), not a fixed code; ERROR_CUBLAS uses the first call that fails without
  the macro (`cublasSetVector` with elemSize 0, then `cublasSgemv` with a null handle), with its
  status, name and message.
- `tests/python/test_sbmc_bench.py`: `layout --quick` and the errors of the new options (option
  `--gset` of the test).
- `src/gpu/CMakeLists.txt`: the four new sources of `sbmc_gpu_bench`; `tests/CMakeLists.txt`:
  the two new tests, `test_gpu_layout` in `test_cuda_rpath`.

## [F08-R2] - 2026-11-28

Phase 08, part 2 of 3: a short general README, the base of the GPU code and the microbenchmarks
of the GPU (E4, first part). No change to the solvers, to sbmc_run, to the results schema or to
the campaigns. Tests: 33 with `cpu` and `cpu-strict`, 43 with `cuda` and `cuda-strict`, 40 with
`t4` and `t4-strict`.

### Added

- `README.md`, new: the problem, the algorithm, what is implemented and compared, correctness,
  TTS99, the platforms, the status, the layout, a quick start; no phases and no measured numbers.
- `include/sbmc/gpu_info.hpp`: `DeviceInfo`, `gpu_device_count()`, `gpu_device_info()`, without
  CUDA types (also in the header check).
- `src/gpu/`: the library `sbmc_gpu` (alias `sbmc::gpu`, CUDA builds only), with `check.hpp` and
  `check.cpp` (`SBMC_CUDA_CHECK`, `SBMC_CUBLAS_CHECK`, `SBMC_CUSPARSE_CHECK`,
  `SBMC_CUDA_CHECK_LAUNCH`, which throw `sbmc::GpuError`), `resources.hpp` (move-only RAII owners:
  `DeviceBuffer`, `PinnedBuffer`, `Stream`, `Event`, the handles of cuBLAS, cuBLASLt and
  cuSPARSE; the copies; `EventTimer`), `gpu_info.cpp`, and `gpu_sampler.hpp` and
  `gpu_sampler.cpp` (`GpuSampler`: nvidia-smi as a child process every 100 ms, windows of
  samples); the library `sbmc_gpu_bench` in `src/gpu/bench/` (bandwidth, compute and launch
  kernels, with the SM clock measured inside the kernels).
- `apps/sbmc_bench.cpp`: `sbmc_bench bandwidth|pcie|compute|launch|all`, one row of the CSV micro
  schema 1 per point.
- Tests: `test_gpu_base` (gpu), `test_gpu_telemetry` (tools, no GPU), `test_sbmc_bench` (gpu,
  Python), `check_bench_sass` (probe, no GPU: the instructions of the compute kernels in the SASS
  of every architecture of the preset).
- `scripts/laptop/f08r2.sh`: builds and tests from scratch, compute-sanitizer (memcheck and
  racecheck) and three rounds of `sbmc_bench all` on the laptop, with a summary of about 20
  lines.

### Changed

- The former `README.md` is now `docs/dev-notes.md`, unchanged (development notes, not
  maintained).
- `include/sbmc/error.hpp`: `sbmc::GpuError`, derived from `sbmc::Error`, with `library()`,
  `code()`, `name()`, `message()`, `expression()`, `file()` and `line()`.
- `CMakeLists.txt`: `src/gpu` with `SBMC_ENABLE_CUDA`; `apps/CMakeLists.txt`: `sbmc_bench`;
  `tests/CMakeLists.txt`: the four tests, the new CUDA executables in `test_cuda_rpath`;
  `src/core/CMakeLists.txt`: `gpu_info.hpp` in the header check.

## [F08-R1] - 2026-11-28

Phase 08, part 1 of 3: the results of phase 07 in the README and the probes of the GPU
environment on the laptop. No change to the code, to CMake, to the presets, to the tests, to the
results schema or to the campaigns.

### Added

- `scripts/laptop/f08r1.sh`: `run "$NOTES"` checks the repository and the toolkit (nvcc
  V13.4.92), builds from scratch and tests `cpu-strict`, `cpu`, `cuda-strict` and `cuda` (33, 33,
  39 and 39 tests, none skipped, no warning), records the device from `smoke_simt`, probes every
  field of nvidia-smi of WSL and of Windows (`VALUE`, `NA`, `INVALID`, `NOT_FOUND`), samples both
  sources every 100 ms at rest and under `ctest -L gpu`, reads the registry value
  `EnableInterface` of the debugger interface (read only) and runs compute-sanitizer memcheck on
  `smoke_simt` and `test_curand_philox`; `sanitizer` repeats the last part. Outputs in
  `results/f08/env/`, logs in `~/sbmc_logs/f08r1/`, a summary of about 20 lines with
  `F08R1_VERDICT`.

### Changed

- `README.md`: Status (phase 07 complete, phase 08 part 1); "Results" subsections for E2 (the
  choices at level 1000 and the new edge b = 2 of SA on G2), E3 (the most severe common level,
  SA/SB) and E9 (the last point of every series); the external check opens with its result (SA
  2.3-2.7 times faster per proposal than dwave-samplers, z and KS PASS) and its values; the new
  subsection "GPU environment probes (phase 08)"; the script in "Tools".

## [F07-R4e] - 2026-11-27

Correction before E9: on the laptop `scripts/laptop/f07r4.sh run` stopped at the bitwise
comparison, since `sbmc_run.exe` with `--instance`, `--out` and `--replica-out` under
`\\wsl.localhost\Ubuntu-24.04\...` (from `wslpath -w`) exited with 1, "cannot compare the two
paths": `std::filesystem::absolute` and `weakly_canonical` of the libstdc++ of MinGW fail on a UNC
path. The campaign would have stopped the same way. No change to the solvers, to the results
schema, to the series and loads of E9 or to the Windows build.

### Changed

- `apps/sbmc_run.cpp`: `--out` and `--replica-out` are compared with `absolute` and
  `weakly_canonical` as before and, when either fails, in their lexically normal forms (of the
  absolute paths, or of the given ones), ignoring case on Windows; a path that cannot be resolved
  is no longer an error by itself (on Linux the only visible difference: a loop of symbolic links
  in the path is reported by the check of the folder, still exit status 1).
- `python/sbmc_campaign.py`: `WindowsCopy` replaces `WindowsPaths`, one mechanism for the series
  of platform `windows` and for `sbmc_e9.py bitwise`: `DEST` from the executable
  (`DEST/build-<preset>/...`), translated once with `wslpath -w` and required on a drive; inputs
  from the same relative path in `DEST/src` (an error before the run when missing); `--out` and
  `--replica-out` in `DEST/runs/<campaign>/`, deleted before each run and moved into the repository
  after exit status 0 (kept there otherwise); the process in `DEST/src`; before the first
  configuration of a Windows executable, `--version` and `DEST/src/.sbmc_build_info` checked
  against `git rev-parse HEAD`.
- `python/sbmc_e9.py`: `bitwise` through `WindowsCopy` (work folder `DEST/runs/bitwise`, both
  Windows builds checked against HEAD).
- Tests: `test_sbmc_campaign_series` (inputs from the copy, outputs in `runs/`, no UNC argument,
  stale work files deleted, a failed configuration and the resumed run, a missing file, another
  commit, a UNC `DEST`), `test_sbmc_e9` (`bitwise` through the copy, another commit),
  `test_sbmc_run` (the loop of symbolic links: the folder, not the comparison; the same file in it
  written in two ways: exit status 2).
- `README.md`: the fact and the correction in "E9 on Windows native", the comparison of `sbmc_run`,
  the runner, the tests.

## [F07-R4d] - 2026-11-23

Correction of F07-R4b and F07-R4c: on the laptop the build of `win-cpu-strict` failed once
(`FAILED: [code=1] apps/sbmc_bruteforce.exe`, `file COPY_FILE failed to copy`), since the copies
of the runtime DLLs of `sbmc_run`, `sbmc_bruteforce` and `sbmc_spectrum` write the same files in
`apps/` and Ninja ran two of them in parallel; on Windows a file being written by one copy cannot
be opened by another. No change to the binaries, to their options or to the list of the DLLs.

### Changed

- `cmake/SbmcWindowsRuntime.cmake`: the links of the targets that copy (their POST_BUILD command
  is part of the link step in Ninja) go to the job pool `sbmc_runtime_copy` of depth 1
  (`JOB_POOL_LINK`), so the copies never run in parallel.
- `cmake/sbmc_copy_runtime.cmake`: a copy that fails stops the build with the DLL, the source,
  the destination and the error (`file(COPY_FILE ... RESULT)`).
- `scripts/windows/build.ps1`: when a build fails, the first line `FAILED:` and the first line
  with `error` of the log, with the lines after it up to an empty line (at most 5), go to
  `build_summary.txt`.
- `README.md`: the race and its correction, in "E9 on Windows native".

## [F07-R4c] - 2026-11-23

Correction of F07-R4b: on the laptop the presets `win-cpu` and `win-cpu-strict` configured, but
the link failed (`GOMP_parallel`, `omp_get_thread_num` and other symbols of libgomp undefined),
since with the MinGW-w64 of CLion FindOpenMP finds no library (`OpenMP_CXX_LIB_NAMES` empty) and
passes `-fopenmp` only to the compilation.

### Changed

- `CMakePresets.json`: `win-base` sets `CMAKE_EXE_LINKER_FLAGS` to `-fopenmp`, as in the test
  made by hand on the laptop; g++ then links libgomp and its threads.
- `README.md`: the reason, in the build on Windows of "E9 on Windows native".

## [F07-R4b] - 2026-11-23

Correction of F07-R4 before the campaign E9 (decision W5): on the laptop the presets `win-cpu`
and `win-cpu-strict` did not configure, since with the MinGW-w64 of CLion (g++ 15.2.0) the static
link of OpenMP fails (`__intrinsic_setjmpex` and `__ms_vsnprintf` undefined) and FindOpenMP does
not find OpenMP. The Windows builds are now linked dynamically, with the runtime DLLs of the
toolchain next to the executables. No change to the C++ code, to Linux or to the campaigns.

### Added

- `cmake/SbmcWindowsRuntime.cmake` (Windows only): the four runtime DLLs of the toolchain
  (`libgomp-1.dll`, `libwinpthread-1.dll`, `libstdc++-6.dll`, `libgcc_s_seh-1.dll`) checked at
  configure time, next to the compiler or from `-print-file-name` (a missing DLL is an error that
  names it); `sbmc_copy_runtime_dlls()`.
- `cmake/sbmc_copy_runtime.cmake`: after every link, the DLLs imported by the executable
  (`objdump -p`) and held by the toolchain, followed through their own imports, copied next to
  it; used for `sbmc_run`, `sbmc_bruteforce`, `sbmc_spectrum` and `sbmc_sa_thresholds`.

### Changed

- `CMakePresets.json`: `win-base` without `-static` and without the cache variables of OpenMP
  (FindOpenMP finds `-fopenmp`); the display names without "static".
- `scripts/windows/build.ps1`: per preset, the line `runtime <preset> dlls=<DLL,...>
  standalone=PASS|FAIL` (the imported DLLs of `sbmc_run.exe` and `sbmc_sa_thresholds.exe` next
  to them or of the system, then `sbmc_run.exe --version` with a PATH without CLion), part of
  `WIN_BUILD`, details in `<preset>_runtime.log`; the empty lines of stderr written to the logs as
  empty lines (not as `System.Management.Automation.RemoteException`); configure with
  `--fresh`, since a reconfigure keeps the `-static` of F07-R4 in `CMakeCache.txt` (verified in
  the sandbox), so every run builds from scratch.
- `scripts/laptop/f07r4.sh`: prints the runtime lines of `build_summary.txt` and requires
  `standalone=PASS` in both presets for `WIN_BUILD`.
- `CMakeLists.txt`, `apps/CMakeLists.txt`, `tests/CMakeLists.txt`: the module and its calls, on
  Windows only.
- `README.md`: the build on Windows (dynamic link, the copy of the DLLs and why, the runtime
  check), Status, limits and layout.

## [F07-R4] - 2026-11-23

Phase 07, part 4 of 4: E9, the OpenMP scaling of C1 and C2 on Windows native (MinGW-w64 GCC of
CLion, built from a copy of the commit) and in WSL2 as the control, with process masks by
efficiency class, the runner extended to series of executables, masks and threads, the analysis
and the bitwise comparison of the two builds. On Linux the rows and the output of `sbmc_run` are
unchanged; no change to the library, to the results schema or to the replica file.

### Added

- `apps/cpu_topology.hpp` (portable): the rules `p1`, `p`, `e` and `all` of `--affinity` as masks
  of the logical processors (index, core, efficiency class), `cpulist` and `cpu_classes`.
- `apps/win_platform.hpp`, `apps/win_platform.cpp` (Windows only, the only code with Windows API):
  the logical processors from `GetLogicalProcessorInformationEx`, the process mask
  (`SetProcessAffinityMask`, read back), the columns `cpu_affinity`, `cpu_classes`, `host` and `os`
  on Windows, the lines of `--print-topology`, stdout in binary mode.
- `sbmc_run --affinity p1|p|e|all` and `--print-topology` (Windows only, elsewhere exit status 2)
  and `--version` (every platform).
- `CMakePresets.json`: the presets `win-cpu` and `win-cpu-strict` (configure, build, test): Ninja,
  g++ from the PATH, `-static` with libgomp linked statically, `binaryDir`
  `${sourceParentDir}/build-<preset>`; on Windows only the C++ tests of the label `cpu`.
- `scripts/windows/stage.sh` (the copy of HEAD with `.sbmc_build_info` and K2000),
  `scripts/windows/build.ps1` (PowerShell 5.1: the toolchain of CLion, the two presets built and
  tested, `build_summary.txt`, `WIN_BUILD`), `scripts/laptop/f07r4.sh` (`stage` and `run`: the
  whole procedure of the laptop with its verdicts).
- `bench/configs/f07_e9.toml`: G1 and K2000, SA and dSB with the parameters of E2, R 1024, five
  series (`win-p1`, `win-p`, `win-e`, `win-all`, `wsl`), 136 configurations.
- `python/sbmc_e9.py`: `analyze` (`e9_summary.csv`, the scaling plots, the checks of
  consistency) and `bitwise` (Windows build against WSL build, with the comparison of the SA
  thresholds on a difference).
- Tests: `test_cpu_topology` (`cpu`), `test_sbmc_e9` (`python`), `test_sbmc_campaign_series`
  (`apps`), the tool `tests/tools/sbmc_sa_thresholds`; 33 tests with `cpu`, 39 with `cuda`, 36
  with `t4`, 18 with the Windows presets.

### Changed

- `python/sbmc_campaign.py`: `[[series]]` (`id`, `sbmc_run`, `platform`, `affinity`, `threads`,
  `base`) with the ids `<id>_<series>_T<threads>`; the Windows series get `--affinity` and the
  paths translated with `wslpath -w`; `threads` of `[campaign]` and stages are not allowed with
  series. Configurations without series run as before.
- `cmake/sbmc_build_info.cmake`: `.sbmc_build_info` in the source folder when git gives no hash
  (the copy for Windows); a malformed file is an error. `.gitignore`: `.sbmc_build_info`.
- `apps/CMakeLists.txt`, `tests/CMakeLists.txt`: the Windows sources and the new tests and tool.
- `README.md`: Status, Requirements, the new options of `sbmc_run`, the runner with series, the
  columns of the environment on Windows, the campaign table, "E9 on Windows native" (procedure,
  series, analysis, bitwise comparison, limits), Tests, Tools and the layout.

## [F07-R3b] - 2026-11-22

Correction of phase 07, part 3 (decision N1): the grid of E2 extended to short S and M on G2 and
G12 for both methods, where the choices of F07-R3 fell on the shortest steps, and the steps of E3
to match. Configurations and documentation only: no executable line changes.

### Changed

- `bench/configs/f07_e2.toml`: S and M in {125, 250, 500, 1000, 2000, 4000, 8000} on G2 and in
  {64, 125, ..., 8000} on G12, the same for SA and dSB; 42 configurations per method on G2, 48 on
  G12, 24 on G15 and 24 on the dense instance, 138 per method and 276 in all, 278 with the stage
  `target`. The 194 configurations of F07-R3 keep their ids; the runner runs only the 84 new ones.
- `bench/configs/f07_e3.toml`: the steps of the grid of E2 of the family (7 on G1, 8 on G11, 4 on
  G14 and K2000): 46 configurations in all.
- `python/sbmc_e3.py`: the docstring of the module only ("the steps" of the grid of E2, not "the
  four steps").
- `README.md`: Status; the table of the campaigns (E2 2 + 276, E3 46); "E2: tuning" (the budget,
  the grids, the factor covered, the paragraph on the extension with the facts of the laptop and of
  the pilot run, and why the other edges are not extended); the external check and E3 after the
  extension. With the extension the index of a configuration in the order of the grid changes, and
  with it the seed of its bootstrap: the bootstrap intervals of the configurations already measured
  change a little, within the noise of the bootstrap (more when the successes are few); P_s,
  T_batch, TTS99 and the Wilson intervals do not.

## [F07-R3] - 2026-11-22

Phase 07, part 3 of 4: the resumable runner of the measurement campaigns with TOML configurations,
the tuning E2 of dSB and SA, the external check of SA with dwave-samplers and E3 on the CPU, with
their analysis tools and plots. Python tools, configurations and documentation only: no C++
code, no change to the results schema or to the replica file.

### Added

- `python/sbmc_campaign.py`: the runner (`run`, `status`, `manifest`): configurations in TOML
  validated in full (exit status 2), the scales h and w of the instances and the line of
  `sbmc_spectrum` in `instances.csv`, stages before the grid (the target best-found), one pair of
  files (results and replicas) per configuration, resuming (complete configurations skipped,
  incomplete ones removed and repeated), stop at the first failure of `sbmc_run`, SIGINT and
  SIGTERM handled, a lock, `campaign.log`, the SHA-256 manifest of `raw/` and its versioned copy,
  `--dry-run` and `--stage`.
- `python/sbmc_e2.py`: the analysis of E2 (`e2_summary.csv`, `selected.csv` with the choice per
  instance and method, the plots of sensitivity and of the chosen configurations).
- `python/sbmc_e3.py`: the analysis of E3 (`e3_summary.csv`, `e3_tts.csv` with the transferred
  configurations, the ratio SA/SB and its conservative interval, the common level;
  `quality_equal_time.csv`; plots 1 and 2).
- `python/sbmc_dwave.py`: the external check of SA against the `SimulatedAnnealingSampler` of
  dwave-samplers (z of the means, two-sample Kolmogorov-Smirnov, nanoseconds per proposal);
  `DWAVE_VERDICT: SKIP` without dwave-samplers.
- `python/requirements-dwave.txt`: dwave-samplers 1.8.0, dimod 0.12.23, networkx 3.7 (optional).
- `bench/configs/f07_e2.toml`, `f07_dwave.toml`, `f07_e3.toml`: the campaigns of phase 07.
- Tests: `tests/python/test_sbmc_campaign.py` (label `apps`), `test_sbmc_e2.py`, `test_sbmc_e3.py`
  and `test_sbmc_dwave.py` (label `python`). 30 tests with the `cpu` presets, 36 with `cuda`, 33
  with `t4`.

### Changed

- `python/requirements.txt`: matplotlib 3.11.2 and its dependencies, pinned, with a header
  comment.
- `scripts/setup_python.sh`: option `--dwave` (also `python/requirements-dwave.txt`, from wheels);
  the summary shows matplotlib and, with `--dwave`, dwave-samplers.
- `tests/CMakeLists.txt`: the four tests, with their folders in the build tree.
- `README.md`: Status part 3 of 4; the section "Campaigns" (the runner, E2, the external check,
  E3); the measurement of the laptop of F07-R2 under "Layouts of the block"; the Python
  requirements; the tests; the repository layout.

## [F07-R2] - 2026-11-22

Phase 07, part 2 of 4: the estimate of the spectrum of J with the Lanczos method, the automatic dt
and c0 of simulated bifurcation, `sbmc_spectrum`, C2 on dense J with the update of the accepting
replicas only, the final check on dense rows in product form. No result of C0, C1, C2 or of the
reference of SA changes: every field of `SbResult` and `SaResult` but the times is that of F07-R1.

### Added

- `include/sbmc/spectrum.hpp`, `src/core/spectrum.cpp`: `SpectrumEstimate`,
  `kSpectrumIterations` (100), `estimate_spectrum` for `Graph`, `DenseSpinGlass` and `Instance`
  (Lanczos in double with full reorthogonalization, a start vector with continuous components from
  the Philox domain 5, restarts after a breakdown, extremes of the tridiagonal matrix by bisection
  with Sturm counts; the same bits for every number of threads), `spectral_dt` (with a factor) and
  `spectral_c0`.
- `apps/sbmc_spectrum.cpp`: `sbmc_spectrum`, one line `SPECTRUM ...` with lambda_min, lambda_max,
  the iterations, the restarts, dt_auto, c0_lambda, c0_sigma and the time.
- `apps/sbmc_run.cpp`: `--dt auto`, `--dt-factor F` (only with `--dt auto`) and `--c0 lambda`; the
  spectrum is estimated once per invocation, inside `t_setup_ms`, only when dt or c0 is derived
  from it; the columns `dt_rule` (`auto`), `c0_rule` (`lambda`), `lambda_min` and `lambda_max`
  filled; exit status 1, before any run, when J = 0.
- Tests: `tests/core/test_spectrum.cpp` (label `cpu`) and `tests/python/test_sbmc_spectrum.py`
  (label `apps`); the cases "detail: cut_dense_rows_unchecked, product form" of `test_instance`
  and "C2: dense J, equal to C0" of `test_sa_openmp`; check 14 of `test_sbmc_run`. 26 tests with
  the `cpu` presets, 32 with `cuda`, 29 with `t4`.

### Changed

- `include/sbmc/philox.hpp`: `RngDomain::spectrum_start` = 5, in the table of the domains.
- `src/cpu/sa_openmp.cpp`: on dense J (a dense `Graph` or a `DenseSpinGlass`) the state of a
  block in lane-major order, with ld = n rounded up to 64 bytes, and the update of the fields only
  in the lanes that accept a proposal; the initial fields as sums of rows of J; the path with
  compressed rows unchanged; both block functions on a 64-byte boundary; the header comment with
  the two layouts, the rule (always lane-major on dense rows) and the measurement of the sandbox.
  The results are those of F07-R1 bit for bit.
- `src/core/instance.cpp`: the inner loop of `detail::cut_dense_rows_unchecked` in product form,
  (S - R) / 2, which vectorizes with AVX2; signature, contract and values unchanged.
- `src/core/CMakeLists.txt`, `apps/CMakeLists.txt`, `tests/CMakeLists.txt`: the new files and
  targets.
- `tests/core/test_instance.cpp`, `tests/cpu/test_sa_openmp.cpp`, `tests/python/test_sbmc_run.py`:
  the new cases; in `test_sbmc_run` the check of every row accepts `dt_rule` `auto`, `c0_rule`
  `lambda` and the lambdas of the rows with an estimate.
- `include/sbmc/sb_sequential.hpp`, `sb_openmp.hpp`, `sa_sequential.hpp`, `sa_openmp.hpp`,
  `solve_times.hpp`, `src/cpu/sb_sequential.cpp`, `src/cpu/sb_openmp.cpp`: comments only (the
  final check and the times of F07-R1, the two layouts of C2; the instance is checked in full by
  `total_weight` and, with the automatic c0, by `auto_c0`).
- `README.md`: the sections "Spectrum of J, automatic dt and c0" and "Layouts of the block", the
  options of `sbmc_run`, the product form in "Times of the solvers", the domain 5, the tests.

## [F07-R1] - 2026-11-21

Phase 07, part 1 of 4 (measuring tools): results schema 2, the separate times of the solvers
(preparation, run, final check), the final check without a second validation of the instance,
`python/sbmc_tts.py` for schemas 1 and 2, the README at the closure of phase 06. No result of the
solvers changes: only the recorded times and the way the cuts are checked.

### Added

- `include/sbmc/solve_times.hpp`: `SolveTimes` (`prep_ms`, `run_ms`, `check_ms`), the three
  consecutive phases of a call of a solver measured with `std::chrono::steady_clock`.
- `include/sbmc/instance.hpp`, `src/core/instance.cpp`: `sbmc::detail::cut_edges_unchecked` and
  `sbmc::detail::cut_dense_rows_unchecked`, the cut of the final check of the solvers without any
  check, exception, allocation or OpenMP (the edge loop without branches; int32 partial sums per
  dense row up to n = 2^24).
- `tests/cpu/test_solve_times.cpp` (label `cpu`): the times start at zero; 16 calls of the four
  solvers with three finite, non-negative times whose sum is at most the duration of the call.
- `apps/sbmc_run.cpp`: `--tag TEXT` (column `run_tag`); the columns `t_prep_ms`, `t_run_ms`,
  `t_check_ms`, `dt_rule`, `c0_rule`, `cpu_affinity` (from `/proc/self/status`), `omp_places` and
  `omp_proc_bind` (read once at startup; a line break in their value gives exit status 1), and the
  empty `lambda_min`, `lambda_max`, `cpu_classes`.
- Tests: the cases `detail:` of `test_instance`; the new checks of `test_results`,
  `test_sbmc_run` and `test_sbmc_tts` (checks 8 to 10).

### Changed

- `include/sbmc/sb.hpp`, `include/sbmc/sa.hpp`: the field `times` (last field) of `SbResult` and
  `SaResult`.
- `src/cpu/sb_sequential.cpp`, `src/cpu/sb_openmp.cpp`, `src/cpu/sa_sequential.cpp`,
  `src/cpu/sa_openmp.cpp`: the times t0 to t3; the initial states of every replica computed in
  the preparation into `final_x` or `final_spins` (C1 and C2: a parallel loop with
  num_threads(min(T_req, B))); in C1 and C2 the final check in a second parallel region; the final
  check with the `detail` functions instead of `cut_direct` ("the direct cut gives" in the
  messages); header comments. The results are those of F06-R2.
- `include/sbmc/results.hpp`, `src/core/results.cpp`: results schema 2, 56 columns
  (`kResultsSchemaVersion` = 2); a file with the header of schema 1 is refused like any other
  header. The replica file does not change.
- `apps/sbmc_run.cpp`: writes schema 2; `t_step_us` from `t_run_ms`; the line on stdout ends with
  `t_run_ms` and `t_check_ms`; header comment, description and footer of the help.
- `python/sbmc_tts.py`: reads results schemas 1 and 2 (exact headers; any other header: exit
  status 1); with schema 2 the batch time is `t_run_ms`, the group has 31 columns and the summary
  the column `t_batch_column`; with schema 1 the summary and stdout of F06-R2, byte for byte.
- `src/core/CMakeLists.txt`: `solve_times.hpp` in the header check, after `initial_state.hpp`.
- `tests/CMakeLists.txt`: the test `test_solve_times`; `SBMC_TEST_DATA_DIR` and `SBMC_DATA_DIR` for
  `test_instance`; comments. 24 tests with the cpu presets, 30 with the cuda presets, 27 with the
  t4 presets.
- `tests/core/test_results.cpp`, `tests/python/test_sbmc_run.py`, `tests/python/test_sbmc_tts.py`:
  schema 2.
- `README.md`: Status; the measurement of phase 06 on the laptop in "C2: simulated annealing with
  OpenMP"; the new section "Times of the solvers"; the final check in the sections of the four
  solvers; "sbmc_run and the results CSV" and "Time to solution" for schema 2; "Tests".

## [F06-R2] - 2026-11-19

Phase 06, part 2 of 2: C2, simulated annealing with OpenMP over blocks of replicas, equal to the
reference bit for bit; `sbmc_run --variant c2`; T2 for C2; the decisions Q3 (`sbmc_tts.py`) and
Q4 (`sbmc_run`) of F06-R1.

### Added

- `include/sbmc/sa_openmp.hpp` and `src/cpu/sa_openmp.cpp` (in `sbmc_cpu`): `run_sa_openmp` and
  `kSaOpenmpReplicasPerBlock` = 32. Blocks of 32 replicas distributed with `schedule(dynamic, 1)`,
  team min(T_req, B), spin-major work areas per thread on 64-byte boundaries, SIMD over the lanes
  (Philox words, decisions, masked update of the local fields); the format of J and the
  accumulator of C1 (int16, int32, int64); thresholds from a table per block and sweep when
  L <= 4096, from a direct call of `sa_threshold` otherwise; best signs rebuilt by replaying the
  sweep of the last improvement; final check of the best and final cuts with `cut_direct`, in
  parallel. Equal to `run_sa_sequential` field by field (threads apart) in every preset.
- `tests/cpu/test_sa_openmp.cpp` (label `cpu`): the constants SA-1 to SA-7 and the new SA-8 and
  SA-9, C2 against C0 on 50 pairs of runs and on the int16 accumulator with direct thresholds,
  independence from the number of threads and from the split of the replicas, the last global
  indices, RB, every precondition.

### Changed

- `apps/sbmc_run.cpp`: `--variant c2` (with `--algo sa`; "--variant c2 requires --algo sa" with dsb
  and bsb), `--threads` with `c1` or `c2` ("--threads requires --variant c1 or c2"), and
  "--replica-out must differ from --out" when the two paths name the same file (exit status 2
  before any run; exit status 1 when the paths cannot be compared); header comment, help and
  footer.
- `python/sbmc_tts.py`: without `--targets` the fractions are 1000, 995 and 990 with `--replicas`
  and 1000 alone without it (decision Q3); docstring and help.
- `src/core/CMakeLists.txt`: `sa_openmp.hpp` in the header check, after `sa_sequential.hpp`.
- `src/cpu/CMakeLists.txt`: `sa_openmp.cpp` in `sbmc_cpu`; header comment.
- `tests/CMakeLists.txt`: the test `test_sa_openmp`; comments. 23 tests with the cpu presets, 29
  with the cuda presets, 26 with the t4 presets.
- `tests/cpu/test_t2.cpp`: the table SA-T2 also with C2 and three threads; header comment.
- `tests/python/test_sbmc_run.py`: the variant c2 against c0 (four_nodes.rudy with the replica
  file, G1 with R = 133 and three threads), the new messages (also `--replica-out` on the `--out`
  file written in four ways), exit status 1 for paths that cannot be compared; `--variant c3`.
- `tests/python/test_sbmc_tts.py`: the default targets without `--replicas` give the three groups
  at 1000 (exit status 0); exit status 2 also for `--targets 1000,995` without `--replicas`, with
  the message of the relaxed targets.
- `README.md`: status, the section "C2: simulated annealing with OpenMP" with "T2 for C2" (paths
  of the test instances, the measurements of the sandbox, a placeholder for the laptop), sbmc_run
  (`--variant c2`, `--threads`, `--replica-out`), the default targets of sbmc_tts, tests and
  layout.

## [F06-R1] - 2026-11-18

Phase 06, part 1 of 2: the sequential reference of simulated annealing and T2 for it,
`sbmc_run --algo sa`, the replica file, the tool of the time to solution, and an error when the row
of `--target best-known` has another n or m.

### Added

- `include/sbmc/sa.hpp` and `src/core/sa.cpp` (in `sbmc_core`): `SaParams`, `SaReplicaResult`,
  `SaResult`; `sa_beta` (geometric schedule of beta) and `sa_threshold` (acceptance threshold in
  [0, 2^32]), defined once with the formulas of F06-C1; `sa_initial_spin` and
  `sa_acceptance_word`, `constexpr` and `SBMC_HD`, from the domains 3 and 4 of Philox.
- `include/sbmc/sa_sequential.hpp` and `src/cpu/sa_sequential.cpp` (in `sbmc_cpu`):
  `run_sa_sequential`, single-spin Metropolis with sequential sweeps, local fields in int64,
  incremental energy, one acceptance word consumed per proposal, best state with strict
  improvement, final check of the best and of the final spins with `cut_direct`; compressed rows
  or dense INT8 J as in C0; no OpenMP.
- `tests/cpu/test_sa_sequential.cpp` (label `cpu`): the reference cases SA-1 to SA-7, properties,
  replica split, the helper functions, instances with one spin, the acceptance rule at its
  boundary (a word equal to the threshold rejects the uphill move), preconditions; exact values in
  every preset.
- `python/sbmc_tts.py`: TTS99 per group of runs and per fraction of the target, with the Wilson
  interval, the bootstrap, the relaxed targets from the replica file and the gaps; summary CSV.
- `tests/python/test_sbmc_tts.py` (label `python`): the fixture of F06-C1 and its expected values,
  reproducibility, every exit status of the tool, a group with skewed times (median, not mean),
  the bootstrap intervals of one group against the procedure written again in the test.

### Changed

- `include/sbmc/philox.hpp`: documentation of the domains 3 and 4 (word k of `sa_acceptance`:
  sweep * n + spin; their use). No change to the code.
- `include/sbmc/results.hpp`, `src/core/results.cpp`: the replica file, schema 1 (13 columns,
  `kReplicaSchemaVersion`, `replica_columns`, `append_replica_rows`); the file part common to
  `append_results_row` and `append_replica_rows` is an internal function, without change of
  behaviour for `append_results_row`.
- `src/core/CMakeLists.txt`: `sa.cpp` in `sbmc_core`; `sa.hpp` and `sa_sequential.hpp` in the
  header check (C++ and CUDA); header comment.
- `src/cpu/CMakeLists.txt`: `sa_sequential.cpp` in `sbmc_cpu`; header comment.
- `apps/sbmc_run.cpp`: `--algo sa` with `--sweeps`, `--beta0` and `--beta1` (required with `sa`,
  not used with `dsb` and `bsb`); `--steps`, `--dt`, `--c0`, `--a0`, `--eval-every` and
  `--variant c1` not used with `sa`; `--steps` and `--dt` checked after the parsing with the same
  messages; the rows of SA (steps = sweeps, beta0 and beta1, empty dt, c0, a0 and eval_every);
  `--replica-out FILE` (requires `--out`, checked before the runs); with `--target best-known`, a
  row with another n or m is an error (exit status 1) instead of a warning; header comment,
  description and footer of the help.
- `tests/CMakeLists.txt`: `test_sa_sequential` and `test_sbmc_tts`; header comment. Tests per
  preset: 22 (`cpu`, `cpu-strict`), 28 (`cuda`, `cuda-strict`), 25 (`t4`, `t4-strict`).
- `tests/core/test_results.cpp`: a case for `replica_columns` and `append_replica_rows`.
- `tests/cpu/test_t2.cpp`: T2 for the SA reference (table SA-T2); header comment.
- `tests/python/test_sbmc_run.py`: the rows of SA and their replica file, `--replica-out` with
  dSB, the new messages of the command line, a replica file with another header, the error on n
  and m (`--name G1` on `four_nodes.rudy`, a table of the test with a right and a wrong row).
- `README.md`: status, the domains 3 and 4, the sections "Simulated annealing (reference)" (with
  T2 for SA) and "Time to solution (python/sbmc_tts.py)", `sbmc_run` with `--algo sa`, the replica
  file and the error on n and m, tests, repository layout.

### Removed

- Nothing.

## [F05-R2] - 2026-11-18

Phase 05, part 2 of 2: C1, simulated bifurcation with OpenMP over blocks of replicas and SIMD over
the replicas of a block, equal to C0 bit for bit in the strict presets (T7) and part of T2;
`sbmc_run --variant c1 --threads T`; the corrections of the review of F05-R1.

### Added

- `include/sbmc/sb_openmp.hpp` and `src/cpu/sb_openmp.cpp` (in `sbmc_cpu`):
  `kSbOpenmpReplicasPerBlock` (RB = 32, the fastest of 8, 16 and 32 in the measurements) and
  `run_sb_openmp(inst, params, threads, trace_steps)`: blocks of RB consecutive replicas
  distributed by an OpenMP loop with `schedule(dynamic, 1)` in a region with
  `num_threads(min(T_req, B))`; one work area per thread on 64-byte boundaries; spin-major layout
  inside a block and `omp simd` loops over its RB lanes, padding lanes included; J dense INT8 or
  in compressed rows, and an int16, int32 or int64 accumulator from the row norm L; the operations
  of C0 in the same order in every lane; final check with `cut_direct` per replica inside the
  region, errors reported after it for the smallest replica. OpenMP 4.5 constructs only, no
  change of the global OpenMP state.
- `tests/cpu/test_sb_openmp.cpp` (label `cpu`): T7 for C1 (the reference cases G1-G6 and GS-G1;
  C1 equal to C0 field by field on 180 pairs of runs in the strict presets), the integer
  accumulators at the limits of int16 and int32, independence from the number of threads and from
  the replica split, other properties, preconditions.

### Changed

- `include/sbmc/sb.hpp`: `SbResult::threads`, the team of the step loop (1 for C0).
- `apps/sbmc_run.cpp`: `--variant c0|c1` and `--threads T` (0 to 1024, only with `c1`: otherwise
  exit status 2 with "--threads requires --variant c1"); the column `threads` from the result;
  header comment, description and footer of the help.
- `apps/sbmc_bruteforce.cpp`: `--threads` from 0 to 1024 (exit status 2 above); header comment.
- `cmake/sbmc_build_info.cmake`: comment of the generated header on `dirty` (uncommitted changes
  to tracked files outside `results/` of the repository root).
- `src/cpu/CMakeLists.txt`: `sb_openmp.cpp` in `sbmc_cpu`; header comment.
- `src/core/CMakeLists.txt`: `sb_openmp.hpp` in the header check (C++ and CUDA).
- `tests/CMakeLists.txt`: header comment; `test_sb_openmp`; `test_sbmc_run` receives
  `--strict-fp`. Tests per preset: 20 (`cpu`, `cpu-strict`), 26 (`cuda`, `cuda-strict`), 23
  (`t4`, `t4-strict`).
- `tests/cpu/test_t2.cpp`: T2 for C1 with three threads (strict presets: equal to C0 replica by
  replica); header comment.
- `tests/cpu/test_bruteforce.cpp`: the instance "Graph n = 10, triangle and 7 isolated nodes"
  (256 optimal partitions spread over many intervals) among the reference optima and in the test
  of the number of threads.
- `tests/python/test_sbmc_run.py`: argument `--strict-fp`; variant `c0` or `c1` and the column
  `threads` in the common checks; exit statuses of `--variant` and `--threads`; the checks of
  `c1` (the column `threads`, rows independent of the number of threads, the default number of
  threads and, in the strict presets, the same results as `c0`).
- `tests/python/test_sbmc_bruteforce.py`: exit status 2 for `--threads 1025` and for a default
  name taken from a file name with a space.
- `README.md`: status (phase 05 complete in the code), section "OpenMP simulated bifurcation
  (C1)" with the choice of RB and the preliminary scaling measurement, `sbmc_run` with
  `--variant c1` and `--threads`, the laptop times of C3 and the extrapolation to n = 40, the
  limit of `--threads` of `sbmc_bruteforce`, T2 for C1, tests, repository layout.

### Removed

- Nothing.

## [F05-R1] - 2026-11-17

Phase 05, part 1 of 2: the exact solution by Gray-code enumeration (C3), parallel with OpenMP,
`sbmc_bruteforce`, the test T2 for C0, and the flag `dirty` of the build information, which now
ignores `results/`.

### Added

- `include/sbmc/bruteforce.hpp` and `src/cpu/bruteforce.cpp` (in `sbmc_cpu`): `kBruteForceMaxSpins`
  (40), `BruteForceResult` and `solve_bruteforce(inst, threads)`: s_0 = +1, the 2^(n-1) codes in
  2^p contiguous intervals distributed by an OpenMP loop with a dynamic schedule, Gray-code order
  inside an interval with the energy and the fields updated in O(n) in int64, exact combination of
  the intervals (results independent of the number of threads), canonical optimum (smallest
  code), number of optimal partitions, team size; checks in the order threads, n, whole instance;
  final check with `cut_direct` and `ising_energy`. OpenMP 4.5 constructs only, no change of the
  global OpenMP state.
- `apps/sbmc_bruteforce.cpp`: runs C3 on one instance (`--instance` or `--dense` with
  `--instance-seed`, `--name`, `--threads`) and writes the line `BRUTEFORCE instance=... config=...`
  on stdout; exit statuses 0, 1 (library, reading) and 2 (command line).
- `tests/cpu/test_bruteforce.cpp` (label `cpu`): reference optima of 15 instances, independence
  from the number of threads, preconditions.
- `tests/cpu/test_t2.cpp` (label `cpu`): T2, C0 against the exact optimum of C3 on seven cases
  (counts of the replicas at the optimum and the best cuts of T2-3 in the strict presets).
- `tests/python/test_sbmc_bruteforce.py` (label `apps`): command line, exit statuses and output
  line of `sbmc_bruteforce`.
- `tests/scripts/test_build_info.sh` (label `tools`): `cmake/sbmc_build_info.cmake` in a temporary
  git repository, twelve cases.
- `tests/data/sparse_24_unit.rudy` (24 nodes, 48 unit edges, maximum cut 40) and
  `tests/data/weighted_isolated_13.rudy` (13 nodes, weights up to 2^31 - 1 of both signs, two
  isolated nodes).

### Changed

- `cmake/sbmc_build_info.cmake`: `dirty` from
  `git status --porcelain --untracked-files=no -- . ":(exclude)results"`: changes under `results/`
  of the repository root no longer mark the build as dirty; header comment.
- `src/cpu/CMakeLists.txt`: `bruteforce.cpp` in `sbmc_cpu`, which links `OpenMP::OpenMP_CXX`;
  header comment.
- `src/core/CMakeLists.txt`: `bruteforce.hpp` in the header check (C++ and CUDA).
- `apps/CMakeLists.txt`: the executable `sbmc_bruteforce`; header comment.
- `tests/CMakeLists.txt`: header comment; `test_bruteforce`, `test_t2`, `test_sbmc_bruteforce` and
  `test_build_info`. Tests per preset: 19 (`cpu`, `cpu-strict`), 25 (`cuda`, `cuda-strict`), 22
  (`t4`, `t4-strict`).
- `README.md`: status (phase 05, part 1 of 2), section "Exact solution by brute force (C3)" with
  `sbmc_bruteforce` and T2, the definition of `dirty`, tests and test data, origin of the reference
  values, repository layout.

### Removed

- Nothing.

## [F04-R2] - 2026-11-16

Phase 04, part 2 of 2: G-set and K2000, the table of best-known values, `sbmc_run` with the
results CSV (schema 1), T6 on the real files and the fingerprints of the trajectories for T7.

### Added

- `data/gset/`: 13 G-set instances (G1, G2, G11, G12, G14, G15, G22, G43, G48, G55, G63, G70, G81),
  byte for byte as published at Stanford, and `SHA256SUMS` with the SHA-256 of all 71 G-set files.
- `data/best_known.csv`: best-known cut values of the 13 instances and of K2000, with status,
  sources and the date of the check; `data/README.md`: origin, checks and format of the data.
- `scripts/fetch_data.sh`: checks the committed G-set files and downloads into `data/raw/` the
  other 58 G-set files and K2000, every file checked against its SHA-256.
- `third_party/CLI11/` (CLI11 2.7.2, BSD-3-Clause): `CLI11.hpp` and `LICENSE`.
- `include/sbmc/results.hpp` and `src/core/results.cpp` (in `sbmc_core`): results schema 1 (44
  columns), `csv_escape`, `csv_line`, `csv_split`, `append_results_row`, `read_best_known`,
  `find_best_known`.
- `cmake/sbmc_build_info.cmake`: build information (git hash, uncommitted changes, compiler,
  build type) written at every build into `<build>/generated/sbmc/build_info.hpp`, only when it
  changes.
- `apps/CMakeLists.txt` and `apps/sbmc_run.cpp`: interface target `sbmc::cli11`, target
  `sbmc_build_info`, and `sbmc_run`, which runs C0 on one instance and appends one row of schema 1
  per repetition (repetition k on the global replicas [kR, (k + 1)R), same seed).
- `tests/core/test_gset.cpp` (T6 on `data/gset/`), `tests/core/test_k2000.cpp` (skipped with 77
  until `scripts/fetch_data.sh --k2000`) and `tests/core/test_results.cpp`, label `cpu`.
- `tests/python/test_data.py` (label `python`): fingerprints of `data/gset/`, P0's reader on the
  13 files, `data/best_known.csv`; `tests/python/test_sbmc_run.py` (label `apps`): command line,
  exit statuses and CSV of `sbmc_run`.

### Changed

- `.gitattributes`: `data/gset/G* -text`, so that git never converts the line endings of the
  G-set files.
- `CMakeLists.txt`: `add_subdirectory(apps)`.
- `src/core/CMakeLists.txt`: `results.cpp` in `sbmc_core`, `results.hpp` in the header check
  (C++ and CUDA); header comment.
- `src/core/sb.cpp`: comments on the three checks of `auto_c0` that cannot fire with a valid
  instance (defensive checks without a test).
- `tests/CMakeLists.txt`: header comment (label `apps`); `test_gset`, `test_k2000` and
  `test_results` in the loop of the core tests; `SBMC_DATA_DIR` for `test_sb_sequential`; the
  function `sbmc_add_python_test` for the Python tests; `test_data` and `test_sbmc_run`. Tests per
  preset: 15 (`cpu`, `cpu-strict`), 21 (`cuda`, `cuda-strict`), 18 (`t4`, `t4-strict`).
- `tests/cpu/test_sb_sequential.cpp`: fingerprints of the whole trajectories of G1-G6 (strict) and
  the domain case GS-G1 on G1 of the G-set (dt = 0.5).
- `third_party/README.md`: section CLI11.
- `README.md`: status (phase 04 complete), requirements, sections "Data" and "sbmc_run and the
  results CSV", dt on graphs with positive weights, defensive checks of `auto_c0`, references of
  T7, tests, tools, repository layout, third-party code.

### Removed

- Nothing.

## [F04-R1] - 2026-11-15

Phase 04, part 1 of 2: sequential simulated bifurcation (C0), the Python reference (P0) and T8.

### Added

- `include/sbmc/sb.hpp` and `src/core/sb.cpp` (in `sbmc_core`): `SbAlgorithm`, `SbParams`,
  `SbReplicaResult`, `SbResult`; `pressure_schedule` (p[m] in double, one rounding to float);
  `auto_c0` for `Graph`, `DenseSpinGlass` and `Instance` (int64 sums with overflow checks, then
  double in a fixed order); `sb_sign` and `sb_update` (`SBMC_HD constexpr`, symplectic Euler
  update and inelastic walls), shared by every variant.
- `include/sbmc/sb_sequential.hpp`, `src/cpu/sb_sequential.cpp` and `src/cpu/CMakeLists.txt`:
  static library `sbmc_cpu` (`sbmc::cpu`) with `run_sb_sequential`, the sequential reference C0
  of bSB and dSB in FP32 (compressed rows for a `Graph`, dense INT8 J for a `DenseSpinGlass`
  with n <= 32768; best-cut rule of F04-C1, section 5.3; final check with `cut_direct`; optional
  trace of the first steps); no OpenMP directive and no public function in the step loop.
- `tests/core/test_sb.cpp` and `tests/cpu/test_sb_sequential.cpp` (label `cpu`): reference bits
  of the pressure, of c0 and of the update; the short trajectory and the cases G1-G6 bit for bit
  in the strict presets; every step of G3-G6 recomputed from the specified operations; properties
  of every preset; replica split; independence from the number of threads; preconditions.
- `tests/tools/sbmc_trace.cpp`: tool of the tests (`<build>/tests/tools/sbmc_trace`) that runs C0
  and writes the binary trace `SBMCTRC1` read by T8.
- `tests/data/torus_4x6_unit.rudy` and `tests/data/torus_4x6_pm1.rudy`: 4 x 6 toroidal grids
  with unit and +-1 weights.
- `python/requirements.txt` (`numpy==2.5.4`) and the package `python/sbmc_ref` (P0, float64 and
  exact integers, NumPy only): `model.py` (rudy reader, couplings, W, E, C, `auto_c0`) and
  `sb.py` (`sign`, `pressure_schedule`, `sb_step`, `run_sb`, `best_from_states`).
- `tests/python/test_p0.py` and `tests/python/test_t8.py` (label `python`, skipped with 77 without
  NumPy): P0 alone, and T8 (coherence, one step at a time, free run, best cut on ten cases, plus
  the exit statuses of `sbmc_trace`).
- `scripts/setup_python.sh`: the virtual environment `.venv` of the project with the pinned NumPy
  (venv bootstrap as in `setup_cuda_pypi.sh`; Python 3.12 or newer).

### Changed

- `CMakeLists.txt`: `add_subdirectory(src/cpu)`; interpreter of the Python tests chosen at every
  configure (`SBMC_PYTHON`, then `.venv/bin/python`, then `python3` from the PATH); summary line
  "Python (tests)".
- `src/core/CMakeLists.txt`: `sb.cpp` in `sbmc_core`; `sb.hpp` and `sb_sequential.hpp` in the
  header check; header comment.
- `tests/CMakeLists.txt`: header comment (labels and folders); `test_sb` in the loop of the core
  tests; `test_sb_sequential`; the tool `sbmc_trace`; `test_p0` and `test_t8`. Tests per preset:
  10 (`cpu`, `cpu-strict`), 16 (`cuda`, `cuda-strict`), 13 (`t4`, `t4-strict`).
- `README.md`: status (phase 04, part 1 of 2), requirements, sections "Sequential simulated
  bifurcation" and "Python reference P0 and T8", tests, origin of the reference values,
  repository layout.

### Removed

- Nothing.

## [F03-R1] - 2026-11-15

Phase 03: the core library, the first library of the project (standard C++20 and OpenMP only,
no CUDA types in the public headers).

### Added

- `include/sbmc/error.hpp`: `sbmc::Error` (derived from `std::runtime_error`), `sbmc::IoError`,
  `sbmc::InvalidArgument`.
- `include/sbmc/philox.hpp`: macro `SBMC_HD`; `U32x4`, `U32x2` (with defaulted `operator==`);
  `philox4x32_10` (Philox4x32-10, header-only, `constexpr`, `noexcept`, host and device, no
  intrinsics); `RngDomain` (`couplings` 1, `sb_initial_positions` 2, `sa_initial_spins` 3,
  `sa_acceptance` 4); `stream_block`, `stream_word` (the stream convention, identical to the
  cuRAND sequence); `coupling_from_word`, `position_from_word`.
- `include/sbmc/instance.hpp` and `src/core/instance.cpp`: `Spin`, `Edge`, `Graph`,
  `DenseSpinGlass`, `Instance = std::variant<Graph, DenseSpinGlass>`; `num_spins`,
  `total_weight`, `ising_energy`, `cut_direct` (int64, cut computed directly) and
  `dense_rows_int8` (INT8 rows of J with padding) for `Graph`, `DenseSpinGlass` and `Instance`;
  `coupling` (implicit dense generator on `(min(i, j), max(i, j))`); full precondition checks
  with `InvalidArgument`; OpenMP over the rows for `DenseSpinGlass`, rows generated in groups of
  four.
- `include/sbmc/rudy.hpp` and `src/core/rudy.cpp`: `read_rudy` and `parse_rudy`, canonical
  graph, `IoError` messages `<source>:<line>: <reason>` and `<source>: <reason>`, the first
  error in input order; a file that cannot be opened, or a directory, gives an `IoError` with
  the path.
- `include/sbmc/initial_state.hpp` and `src/core/initial_state.cpp`: `initial_position`
  (`SBMC_HD constexpr`), `InitialState`, `make_initial_state` (replica-major x0, global replica
  indices, OpenMP).
- `src/core/CMakeLists.txt`: INTERFACE target `sbmc_headers` (`sbmc::headers`), static library
  `sbmc_core` (`sbmc::core`), header check `sbmc_header_check` (C++, every preset) and
  `sbmc_header_check_cuda` (nvcc, CUDA presets), generated units that include each public
  header twice.
- Tests: `test_philox` (T11, CPU part), `test_instance` (T1, T5 for dense INT8 rows, T12, int64
  sums, preconditions), `test_rudy` (T6 on example inputs), `test_initial_state` (x0), label
  `cpu`, in `build/<preset>/tests/core/`; `tests/data/four_nodes.rudy`;
  `test_curand_philox` (T11, GPU part: cuRAND, the project's Philox and x0 on the device, label
  `gpu`, in `build/<preset>/tests/gpu/`, listed in `test_cuda_rpath`).
- `README.md`: section "Core library" (instances, rudy reader rules, domains and stream rule,
  cuRAND equivalence, conversions, initial positions, origin of the reference values) and
  section "Tests" (labels, folders, tests per preset).

### Changed

- `CMakeLists.txt`: `add_subdirectory(src/core)` after `include(cmake/SbmcFlags.cmake)`.
- `tests/CMakeLists.txt`: header comment (labels and folders); the four core test executables;
  `test_curand_philox` in the CUDA block, before `test_cuda_rpath`. Tests per preset: 6 (`cpu`,
  `cpu-strict`), 12 (`cuda`, `cuda-strict`), 9 (`t4`, `t4-strict`).
- `README.md`: status (phase 03), test labels moved to the section "Tests", repository layout.

### Removed

- Nothing.

## [F02-R3] - 2026-11-14

Phase 02, correction after the first run on Kaggle: the image's Python has no ensurepip, so
`python3 -m venv` could not create the toolkit's virtual environment.

### Added

- `scripts/setup_cuda_pypi.sh`: fallback for the virtual environment. When `python3 -m venv`
  fails, or an existing environment has no working pip, the incomplete environment is removed
  (only `<prefix>/venv`), recreated with `python3 -m venv --without-pip` and given pip by the
  system pip (`python3 -m pip --python <venv>/bin/python install pip`, pip >= 22.3, checked
  before anything is installed). The summary gains the line "venv bootstrap" (`existing`,
  `ensurepip` or `system pip <version>`).
- `scripts/kaggle_run.sh`: `venv_bootstrap` in the `[toolkit]` section of `summary.txt`.

### Changed

- `scripts/setup_cuda_pypi.sh`: without ensurepip and without a system pip >= 22.3 the script
  stops with an error that names both remedies, without installing anything.
- `README.md`: the fallback, in the toolkit section.

### Removed

- Nothing.

## [F02-R2] - 2026-11-14

Phase 02, corrections after the review of F02-R1: CUDA libraries always from the project's
toolkit, whatever `LD_LIBRARY_PATH` says.

### Added

- `cmake/SbmcFlags.cmake`: INTERFACE target `sbmc_cuda_rpath` (alias `sbmc::cuda_rpath`) with
  the linker option `--disable-new-dtags`, so that executables record the lib-shim as RPATH,
  searched before `LD_LIBRARY_PATH`, instead of RUNPATH; rule: every executable that loads CUDA
  libraries links it.
- `tests/scripts/check_rpath.sh` and the test `test_cuda_rpath` (label `tools`, CUDA builds
  only): every CUDA executable has an RPATH folder with `libcudart.so.13` and no RUNPATH; exit
  code 77 without readelf.
- `tests/smoke/smoke_simt.cu`: compiled and loaded versions of the CUDA runtime and cuBLAS
  (`cuda_runtime_compiled`, `cuda_runtime_loaded`, `cublas_compiled`, `cublas_loaded`) with
  `CUDA_RUNTIME_MATCH` and `CUBLAS_MATCH`; a mismatch prints `SIMT_VERDICT: FAIL` and exits
  with 1, also without a GPU.
- `scripts/kaggle_run.sh`: RPATH and RUNPATH of `smoke_simt` and its compiled and loaded
  versions in `summary.txt`.

### Changed

- `tests/CMakeLists.txt`: `smoke_simt`, `smoke_tile`, `fma_probe_tile_fmad_on` and
  `fma_probe_tile_fmad_off` link `sbmc::cuda_rpath`.
- `README.md`: why CUDA executables use RPATH, the `sbmc::cuda_rpath` rule and
  `test_cuda_rpath`; `smoke_simt` and `summary.txt` descriptions.

### Removed

- Nothing.

## [F02-R1] - 2026-11-14

Phase 02: builds and tests on Kaggle's two Tesla T4 with the PyPI toolkit 13.4.3.

### Added

- `CMakePresets.json`: hidden bases `t4-base` (CUDA on, Tile off, sm_75 only, FMA contraction
  on) and `t4-strict-base` (FMA contraction off).
- `scripts/setup_cuda_pypi.sh`: option `--presets laptop|t4`. `laptop`, the default, writes the
  same `CMakeUserPresets.json` as before (`cuda`, `cuda-strict`); `t4` writes the presets `t4`
  and `t4-strict`, with one build job per CPU, and records the set in `vendor.sbmc.presets`.
- `scripts/kaggle_run.sh`: Kaggle runner. Context, toolkit setup, configure, build from scratch
  and ctest of `t4-strict` and `t4`, `smoke_simt`, environment report, `summary.txt`, secret
  scan and archive; exit codes 0 (passed), 1 (failed), 2 (no usable GPU).
- `scripts/env_report.sh`: `[platform]` section (`KAGGLE_DOCKER_IMAGE`,
  `KAGGLE_KERNEL_RUN_TYPE`), number of GPUs and `nvidia-smi topo -p2p r` / `-p2p w` in `[gpu]`,
  `[communication]` section (mpirun path and version, NCCL version from `nccl.h` or, without
  the header, the library file resolved by `ldconfig -p`).
- `README.md`: section "Running on Kaggle (2 x T4)" with the notebook cell.

### Changed

- `tests/smoke/smoke_simt.cu`: vector addition, cuBLAS SGEMM and cuBLASLt handle run on every
  visible device, with `device<i>_...` lines and a `device<i>_verdict` line per device. The
  existing lines keep their names and report the totals over all devices; `SIMT_VERDICT: PASS`
  only when every device passes.
- `tests/smoke/smoke_common.cuh`: optional verdict of the part being checked
  (`set_part_verdict_key`), printed as FAIL before the final verdict when a check fails.
- `scripts/setup_cuda_pypi.sh`: CUDA 12.x is refused as not supported by the project (decision
  of phase 02); `--presets` together with `--no-presets` is an error.
- `scripts/env_report.sh`: `--preset` documented for `cuda`, `cuda-strict`, `t4`, `t4-strict`.
- `README.md`: status, presets table (`t4`, `t4-strict`), toolkit section, `smoke_simt` and
  tools.

### Removed

- `CMakePresets.json`: hidden bases `cuda12-base` and `cuda12-strict-base` (building with CUDA 12
  is no longer a requirement).
- `README.md`: references to CUDA 12.

## [F01-R2] - 2026-11-13

Phase 01, corrections after the review of F01-R1.

### Added

- `scripts/setup_cuda_pypi.sh`: the `nvdisasm` extra of the metapackage, so `cuobjdump -sass`
  works without manual steps; new checks (`nvdisasm --version`, nvidia-nvjitlink equal to
  nvidia-cuda-nvcc, `cuobjdump -sass` on the Tile kernel of the minimal probe); summary lines
  for nvdisasm and nvidia-nvjitlink.
- `scripts/env_report.sh`: `nvdisasm` version and a `python_packages` block with the `cuda*` and
  `nvidia*` packages of the toolkit's virtual environment.
- `tests/scripts/test_sync_from_zip.sh`: scenario (i), sync in a git worktree (`.git` is a
  file); scenario (a) also checks that `.cache/`, `__pycache__/` and a `*.nsys-rep` report
  survive the sync.
- `README.md`: how to read the SASS of an executable with `cuobjdump -sass`.

### Changed

- `cmake/SbmcFlags.cmake`: no `-Wpedantic` for the host compiler of CUDA files (it reported
  every line directive generated by nvcc); C++ files keep it.
- `scripts/setup_cuda_pypi.sh`: nvidia-nvjitlink pinned to the version of nvidia-cuda-nvcc
  (13.4.92 for CUDA 13.4.3), also on an existing environment with another version.
- `.sync-exclude`: `.git` without trailing slash (a file in git worktrees); new entries
  `.cache/`, `__pycache__/`, `*.nsys-rep`, `*.ncu-rep`.
- `README.md`: toolkit installation (nvdisasm, nvjitlink pin) and synchronisation (ignored local
  files never deleted, manual update of `.sync-exclude` after exit code 2).

### Removed

- Nothing.

## [F01-R1] - 2026-11-13

Phase 01: repository scaffolding, CUDA toolkit setup from PyPI, tools and smoke tests.

### Added

- CMake project `sbmc` 0.1.0 (C++20, CUDA optional) with options `SBMC_ENABLE_CUDA`,
  `SBMC_ENABLE_TILE`, `SBMC_ENABLE_MPI`, `SBMC_ENABLE_NCCL` (both stop the configure: planned for
  phases 16/17) and `SBMC_STRICT_FP`, plus a configuration summary.
- `cmake/SbmcFlags.cmake`: interface target `sbmc::flags` with warnings, Release optimisation
  and explicit FMA contraction (`-ffp-contract` on the host, `--fmad` on the device).
- `CMakePresets.json`: presets `cpu` and `cpu-strict`; hidden bases `cuda-base`,
  `cuda-strict-base`, `cuda12-base`, `cuda12-strict-base`.
- `scripts/setup_cuda_pypi.sh`: installs `cuda-toolkit==13.4.3` from PyPI into a virtual
  environment, creates the library shim, checks the tools and a minimal Tile compilation, and
  generates `CMakeUserPresets.json` with the `cuda` and `cuda-strict` presets.
- `scripts/sync_from_zip.sh`: applies a delivery zip after structure checks, a dry run and a
  confirmation.
- `scripts/env_report.sh`: environment report in `results/env/`.
- Tests: `test_sanity` (doctest: OpenMP, build mode), `test_sync_from_zip` (scenarios a-h),
  GPU smoke tests `smoke_simt`, `smoke_tile`, `fma_probe_tile_fmad_on`, `fma_probe_tile_fmad_off`.
- `third_party/doctest` 2.5.3 (MIT).
- `.gitignore`, `.gitattributes`, `.clang-format`, `.sync-exclude`, `LICENSE` (MIT), `README.md`.

### Changed

- Nothing (first delivery).

### Removed

- Nothing (first delivery).
