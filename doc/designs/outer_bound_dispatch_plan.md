# Outer-bound dispatch: implementation plan

Status: draft, 2026-12-17. Branch `outer-bound-dispatch-design`
(DLWoodruff/mpi-sppy-1). The design is `outer_bound_dispatch_design.md`
in this directory; "section N" below means a section of it.

Scope: phase 1, the Lagrangian outer bound with the dispatcher of section 3
and the software design of section 10. Phase II is listed at the end.

## Ground rules for every pull request

- Each pull request targets Pyomo/mpi-sppy `main` and is merged before the
  next one is opened. Fork-internal stacked pull requests get no CI. Work
  that follows is listed in the pull request description; there is no
  upstream issue tracking the series (decided 2026-12-17).
- Merge upstream `main` into the branch before pushing (no rebase).
- Run locally, in `mpisppy12` with its `mpiexec` first on `PATH`:
  `python -m ruff check .`, the tests of every symbol the change touches
  (grep `mpisppy/tests` for them), `test_aphfw_hub.py`, and `ctest`. Build
  the C++ for HiGHS (as CI does) and for Gurobi and CPLEX. Xpress runs only
  on the cluster.
- A new test file is registered in `.github/workflows/test_pr_and_main.yml`
  and in `run_coverage.bash`. CI job names are never changed (they are
  required checks): new tests go into the `aphfw-highs` job, whose check
  name stays "FW-APH hub (HiGHS build)". A missing solver fails a test; it
  is never skipped.
- New `.cpp`/`.hpp` files get the header (`addheader -c addheader-cpp.yml`).

## Pull request 1: move the C++ to `mpisppy/cpp/`

Done: Pyomo/mpi-sppy#980, merged 2026-12-18 (f833fb03).

Files move; nothing else changes (section 10.1).

- `git mv mpisppy/aphfw_cpp` to `mpisppy/cpp`, with `FWAPH/`, its
  `python/` bindings and its `tests/` under `mpisppy/cpp/aphfw/`;
  `solver_interfaces/`, `utils/`, `config/`, `cmake/` and the build files
  (`CMakeLists.txt`, `pyproject.toml`, `build.py`) at the top.
- Paths updated: the CMake files, `build.py`, `mpisppy/opt/aphfw.py`
  (`_APHFW_SRC` and the build messages), `cfg_vanilla.py`,
  `mpisppy/tests/utils.py`, `test_aphfw_hub.py` and its driver scripts,
  the `aphfw-highs` job (build command, `cmake -S`, the `gcovr` filters),
  `run_coverage.bash`, `doc/src/aphfw.rst`, `doc/src/code_coverage.rst`.
- Kept: the Python module name `aphfw_cpp`, the `aphfw_` options, the
  pip distribution name, the CI job.
- `doc/src/aphfw.rst` gives the new build and install commands and says the
  old ones (`python -m mpisppy.aphfw_cpp.build`,
  `pip install ./mpisppy/aphfw_cpp`) stopped working, and when. Nothing
  points from the old commands to the new (section 8).
- Check: `git diff -M --stat` shows only renames plus the path edits;
  `test_aphfw_hub.py`, `ctest` and a farmer run give the numbers they gave
  before the move.

## Pull request 2: solver-layer changes for phase 1

Done: Pyomo/mpi-sppy#981, merged 2026-12-19 (f9573d07).

Section 10.6, items 1, 3 and 5. Each is new behavior a caller asks for;
FW-APH's behavior does not change.

1. A stopped MIP with no incumbent returns its best bound and a
   termination code, when the caller asks; otherwise it throws as now. In
   all four solver children (section 3.6, item 1).
2. A caller may supply the Gurobi environment (`GRBEnv`); with none, the
   interface makes its own, as now. Gurobi only (design, section 8): CPLEX
   keeps its environment inside each `IloCplex`, Xpress initializes once
   per process, and HiGHS has none.
3. A W-only objective update beside `fullObjectiveRebuild()`; the debug
   files (`numeric_debug.lp`, `model.ilp`) are written only when asked,
   and FW-APH asks.

Tests (C++, HiGHS in CI): a MIP stopped by a time limit before any
incumbent gives a finite best bound when asked and throws when not; a
supplied environment is used and reused across two models loaded one
after the other; the W-only update gives the same objective as a full
rebuild on the existing small test problems. `test_aphfw_hub.py` and the
FW-APH `ctest` cases pass unchanged.

## Pull request 3: the dispatcher and the Lagrangian spoke

One pull request (decided 2026-12-17), so the dispatcher arrives with its
first user. It is reviewed in two commits: the dispatcher with a stand-in
solve, then the Lagrangian spoke.

### The dispatcher

`mpisppy/cpp/dispatch/`, a second module of the same build. Everything of
section 10 that does not need a solver:

- the module and its pybind11 interface (section 10.2), taking the
  cylinder communicator from mpi4py as `aphfw_bindings.cpp` does, and
  checking for `MPI_THREAD_FUNNELED`;
- pods (`MPI_Comm_split_type`, or a given pod size), the startup table, the
  claim, pass-input and record windows, pass start and the claim counter
  (sections 3.3 and 10.4);
- steals, until every other pod has been found empty; the end of a pass (`MPI_Iallreduce` with the killed mark and the
  failed count), and MPI calls while the dispatching thread waits;
- K worker threads, M held models and K streaming slots, one environment
  per held model and per slot (section 10.5);
- the kill callback (section 10.3);
- the counters of section 3.8, reduced at the end of the run;
- pass kinds (section 10.1), with a stand-in kind, for tests only, whose
  solve sleeps for a time given per subproblem and pass.

Tests: `ctest` under `mpiexec -np 4` with the stand-in: every subproblem
solved exactly once per pass over many passes, with pod sizes 1, 2 and 4;
steals when one pod's work is longer; a kill in mid-pass ends `run_pass`
on every rank with `killed`; a rank with no home subproblems. A Python
test drives the same through the bindings.

### The Lagrangian spoke, from MPS files

- The Lagrangian pass kind: W set and on, nonant bounds set, the best
  bound accepted by termination condition (section 10.6).
- `DispatchLagrangianOuterBound` (`mpisppy/cylinders/
  dispatch_lagrangian_bounder.py`), with the skeleton built from the JSON
  files (as `mpisppy/agnostic/agnostic.py` does) and `main` as in section
  10.2; the APH projection of W stays in Python.
- `Config.dispatch_args()` and `dispatch_lagrangian_args()` with
  `--lagrangian-dispatch` (section 10.7);
  `cfg_vanilla.dispatch_lagrangian_spoke`; `generic_cylinders` wiring;
  `SPOKE_BUILD_ORDER` and `SPOKE_FLAGS`; the new options in
  `NON_STRUCTURAL_CFG_KEYS`; the check that the module was built for
  `--solver-name`.
- Input: `--mps-files-directory` only. The node-local directory option
  copies a pod's files at startup; a stolen file is read from the files
  directory (section 3.4).
- End-of-run statistics printed by the spoke's rank 0.
- Documentation: a short page in `doc/src` on the spoke and its options.

Tests: the three-way bound check of section 10.8 (EF, Python Lagrangian,
C++ Lagrangian at W = 0 and at a fixed W from a file; farmer with integers
and a small sslp; M ≥ homes, M < homes, pod size 1, bundles), with the MPS
files written by the existing write-and-stop mode
(`--write-scenario-lp-mps-files-dir`). An end-to-end run with
`--lagrangian-dispatch` and `--xhatshuffle` that closes farmer's gap to
the EF optimum.

## Pull request 4: Pyomo input

The hub writes the files during a run (section 8 and 10.7):

- the routine that decides whether the hub has files to write: none for
  `--mps-files-directory`; for a Pyomo model with `--lagrangian-dispatch`,
  `write_scenario_files` on the hub, one set per bundle when the run
  bundles, then a barrier on the global communicator; written after the
  hub's constructor, so after presolve, and before `PH_Prep` attaches W
  and prox (section 8);
- `--write-scenario-lp-mps-files-dir` used as the directory during a run,
  which `_do_decomp` refuses today (`mpisppy/generic/extensions.py`); the
  write-and-stop mode keeps working;
- with no directory given, `tempfile.mkdtemp` under the working directory
  on global rank 0, broadcast, and removed at the end of the run; a
  directory the user gave is never removed;
- the time the hub spent writing, in the startup statistics.

Tests: farmer with integers from its Pyomo module, with and without a
directory (the default one is gone after the run, a given one is kept),
with bundles; the write-and-stop mode unchanged. With `--presolve`, a
model whose bounds presolve tightens: the hub's files carry the tightened
bounds, and their objective has no W or prox terms.

## Pull request 5: per-pass and per-solve rows

The two CSV options of section 3.8 (off by default). Kept apart because
the simulation of section 9 is their only user so far, and pull request 3
is already large.

## Measurements (after pull request 3)

On the cluster, the items of section 9 that need it: claim time across
nodes with MPICH (with and without `MPICH_ASYNC_PROGRESS=1`) and OpenMPI
(issue #869); node-local reads and the startup copy with all nodes copying;
Xpress on uc; a larger instance for the claim-order simulation, from the
per-solve rows. Results go into section 9 of the design.

## Phase II

- The timed gap rule in C++ and telling its stop from a kill interrupt
  (section 10.6, items 2 and 4). When that pull request opens, post an
  issue proposing the rule for FW-APH, linked from it.
- The box bound transfer, the early bound and mixed passes (section 5).
- Saving records in checkpoints (section 10.9).
- Sending a stolen file over MPI, only if the cluster runs show
  filesystem load (section 3.4).
- Later: the xhat pass kind and its spoke (section 10.1); runs without
  Pyomo models (section 7); sampled bounds (section 6).

## Questions for DLW

1. The pip distribution's name. It is `aphfw-cpp` (`name =` in
   `mpisppy/cpp/pyproject.toml`), but after pull request 3 the same install
   holds both `aphfw_cpp` and `mpisppy_dispatch`. Rename it in pull request
   3 (proposed `mpisppy-cpp`), or keep it? A rename changes only that line,
   what `pip list` shows, and the docs; no import or build command changes.
   FW-APH has two users, and each would run `pip uninstall aphfw-cpp` before
   installing under the new name; `doc/src/aphfw.rst` would say so. The
   proposed name is not liked (2026-12-17); needed before pull request 3.
   (The module name was settled 2026-12-18: `mpisppy_dispatch`.)
