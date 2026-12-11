# Outer-bound dispatch: a subproblem dispatcher for the Lagrangian bound

Status: draft, high-level issues first. Branch `outer-bound-dispatch-design`
(DLWoodruff/mpi-sppy-1, off Pyomo/mpi-sppy `main` at aae36546).

Scope for now: the Lagrangian outer bound, with MIP subproblems. Other outer
bounders, and the stochastic (sampled) bounds of section 6, come later.

## 1. Goal

A Lagrangian spoke today solves every one of its scenarios, at one W, on every
pass, and each rank must hold all of its scenarios as live Pyomo models with
live solver instances. The number of ranks given to the spoke therefore sets
both its memory and its concurrency. We want a spoke where:

- a rank can own more subproblems than it can solve at once (and, possibly,
  more than it can hold in memory at once);
- a parameter sets the number of simultaneous solves on a rank;
- all ranks solve for the same W, and keep dispatching until every subproblem
  has a bound at that W, then report one bound;
- hub iterations that arrive while a pass is running are skipped (they get no
  bound of their own; see section 5 for a cheap bound for them).

The unit of work is a *subproblem*: a scenario, or a proper bundle when the
run uses bundles. From section 3 on, "subproblem" means that unit.

The dispatch would be written in C++, borrowing the solver layer from
`mpisppy/aphfw_cpp`, but much simpler than the FW-APH group controller: no
Frank-Wolfe, no asynchronous MPI inside the C++.

## 2. What is in place now

### 2.1 Stopping a subproblem solve on time *and* gap

**Yes, but only on hubs.** `--timed-mipgap "gap1:time1 gap2:time2 ..."`
installs `mpisppy/extensions/timed_mipgap.py`: after `time_k` seconds, the
solve stops if its relative gap is below `gap_k`. It is attached by
`cfg_vanilla.add_timed_mipgap`, which is called from `ph_hub`, `cg_hub`,
`dualcg_hub` and `subgradient_hub` only. `lagrangian_spoke` does not call it.

- It needs a persistent solver (cplex, gurobi or xpress persistent); the
  callback setters are in `mpisppy/utils/callbacks/termination/`.
- The callback is Python, run on every solver callback invocation.
- The extension's `pre_solve` is called from `SPOpt.solve_one`, which the
  Lagrangian spoke also uses, so attaching the extension to the spoke dict
  looks mechanically possible. Not tried.

What the Lagrangian spoke does have: per-spoke solver options
(`--lagrangian-iter0-mipgap`, `--lagrangian-iterk-mipgap`,
`--lagrangian-solver-options`, so e.g. a `TimeLimit`). For an *outer* bound a
time limit is always safe: the spoke reports the solver's best bound
(`outer_bound_only=True`), and a best bound from a stopped MIP is valid, just
weaker. The timed gap rule is about not wasting time, not about validity.

### 2.2 Does the spoke use one coherent W across a pass?

**Yes.** Two mechanisms:

1. The W read is coherent across ranks. `Field.DUALS` is in
   `_STRICT_COHERENCE_FIELDS` (`spcommunicator.py`): a read assembled from
   several hub ranks is rejected unless every source is at the same
   `write_id`, and `_write_ids_agree` then requires every spoke rank to have
   accepted the same `write_id` (two Allreduces on the cylinder communicator).
   This covers unequal rank counts (`--lagrangian-rank-ratio`, see
   `doc/src/flexible_ranks.rst`), where a spoke rank owns more scenarios than a
   hub rank and assembles its W from several hub ranks.
2. The W is held for the whole pass. `LagrangianOuterBound.main` calls
   `update_Ws()` only between passes; `_set_weights_and_solve` copies the
   received W into the scenarios and then `solve_loop` solves all of them, so
   hub iterations completed during the pass are not seen until the next read.
   A pass can therefore span many hub iterations, and the bound sent is for one
   hub iteration's W.

The exception is an APH hub (`publishes_asynchronous_duals`): the spoke takes
each rank's latest piece and projects the assembled W onto
$\sum_s p_s W_s = 0$ before solving (`project_W_to_zero_sum`).

### 2.3 Other pieces that help

- `--lagrangian-rank-ratio`: fewer, more heavily loaded spoke ranks.
- `outer_bound_only`: the spoke does not load solutions.
- `receive_nonant_bounds()` before every pass: bounds tightened elsewhere make
  the relaxation tighter (and feed the box terms of section 5).
- `subgradient_while_waiting`: the spoke takes its own subgradient step when no
  new W has arrived.
- Proper bundles: fewer, larger subproblems with a tighter Lagrangian bound.
- `certified_outer_bound` (PR #838): its box underestimator is the same
  arithmetic as the bound transfer in section 5.
- `mpisppy/extensions/scenario_lp_mps_files.py` (`write_scenario_files`):
  writes each scenario as MPS plus a nonant JSON file; FW-APH's C++ reads
  these. The dispatcher would read the same files.

## 3. The dispatcher

### 3.1 Unit of work: a pass

A *pass* is one W (one accepted hub `write_id`) and every subproblem the
cylinder owns. A pass ends when each subproblem has a bound at that W (a
solver best bound, possibly from a stopped solve). Then one Allreduce of
$\sum_s p_s \underline{L}_s(W_s)$ over the cylinder, with $s$ running over
subproblems and $p_s$ their probabilities, gives the bound to send.

At the start of a pass all ranks accept the same W, which the existing
collective read already guarantees (section 2.2). The pass copies W into
storage it owns, so a read for the next pass cannot overwrite it.

### 3.2 Within a rank

A rank's capacity is limited by both cores and memory, so there are two
parameters:

- **K**, simultaneous solves on a rank (worker threads). With solver threads
  per solve, K times that is the core budget; it has to fit under
  `--max-solver-threads`.
- **M**, models held in memory on a rank. K ≤ M ≤ N_r, where N_r is the
  number of subproblems the rank owns.

M < N_r is a case the design has to handle, not an option. A model that is not
held is loaded from its MPS file when its turn comes and dropped after. To
keep a reload from being a cold start, the dispatcher keeps a small record for
every subproblem, held or not: the last incumbent (for a MIP start) and the
last bound with the W it was for (for section 5). On sslp and uc the
incumbent is all a live Gurobi model gains over a reloaded one (section 3.6),
so no basis is kept.

Which models to hold. Every pass visits every subproblem once, in a cycle,
and least-recently-used eviction misses on every access of a cyclic pattern.
So instead: hold a fixed set of M − K subproblems for the whole run, and stream
the rest through the remaining K slots. The held set should be the subproblems
that gain most from staying loaded. With the incumbent saved, that gain is
the reload time (section 3.6), so: the subproblems with the largest reload
time relative to their solve time. Both are measured during the first passes;
the held set could be chosen after pass 1 and left fixed, or revised now and
then.

Order within a pass: longest-expected-first, using each subproblem's last solve
time, so the slow ones do not form the tail.

### 3.3 Across ranks

- **Static ownership (phase 1; decided).** Each rank owns a fixed set of
  subproblems, as now. Keeps model affinity, so persistence works. The pass
  ends with the slowest rank.
- **Dynamic sharing (later).** A shared counter (`MPI_Fetch_and_op` on a
  window) hands out the next subproblem to whichever rank is free. Balances
  load, but a subproblem lands on a rank that may not hold its model, so it
  loses the warm start unless every rank can hold every model.

### 3.4 Python and C++ split

Proposed: the spoke stays a Python class (communication with the hub,
`update_Ws`, `send_bound`, the kill signal, the final Allreduce), and calls
C++ through pybind11 for the pass: `run_pass(W) -> per-subproblem bounds`,
releasing the GIL while the workers run. The C++ does no MPI. This is the
main simplification relative to `FWAPH/groupController.hpp`, which overlays
asynchronous MPI on its worker threads.

The kill signal maps onto what is already there: `SolverInterface` has an
abort flag and `interruptSolve()`, callable from another thread.

What C++ buys over the current Python spoke is (a) several solves at once on a
rank without the GIL and (b) no Pyomo models on the spoke ranks. Persistence
alone is not a reason: the Python spoke with `gurobi_persistent` already keeps
its gurobipy models between passes.

Nonant ordering: the hub's flat W list must be mapped to the nonant order in
each subproblem's JSON file. `mpisppy/opt/aphfw.py` already does this for
FW-APH. For bundles, the files have to be written per bundle (whoever writes
them; see section 8).

A pass need not change W. If it instead sets each subproblem's nonant bounds
to a candidate $\hat{x}$ (W off), the same pass evaluates that candidate: the
work an xhat spoke does today in Pyomo. So the C++ could serve both bounds,
with the pass's change to the subproblems as its input. Section 7.

### 3.5 Question 1a: does the aphfw_cpp solver layer fit?

Mostly. `SolverInterface` (`solver_interfaces/solver_interface.hpp`) loads a
scenario from MPS plus nonant JSON, takes W by `attach_W`, has
`set_WOn(true)` / `set_proxOn(false)`, rebuilds the objective with
`fullObjectiveRebuild()`, and `solve()` returns `{obj, bnd}` with `bnd` the
solver's best bound. There are Gurobi, CPLEX, Xpress and HiGHS children. No FW
code is needed. Changes needed:

1. **A stopped MIP with no incumbent throws, in all four children.** Gurobi
   accepts `GRB_TIME_LIMIT` only when `SolCount > 0`; HiGHS accepts
   `kTimeLimit` only with a solution; CPLEX throws when `solve()` returns
   false; Xpress throws on `XPRS_MIP_NO_SOL_FOUND`. For a bound, the best
   bound is valid with no incumbent.
2. **Interrupted solves are discarded.** `GRB_INTERRUPTED` returns `{0, 0}` and
   the caller is told to discard it. That is right for the kill signal, but a
   timed-gap stop done with `terminate()` also ends as `GRB_INTERRUPTED`, and
   its best bound must be kept. The interface has to tell the two apart.
3. **One GRBEnv per subproblem.** Each `GurobiInterface` constructs its own
   environment. With many models per rank that is memory and, under some
   license types, a license checkout per environment. Gurobi does not allow
   concurrent solves of models in one environment, so the natural layout is
   one environment per worker thread, which ties each held subproblem to a
   worker.
4. **A timed gap rule in C++.** Done as a C++ callback it costs no Python per
   invocation. Needs a callback in each solver child.
5. Smaller: `fullObjectiveRebuild()` rebuilds the whole objective for a W-only
   change (setting the `Obj` attribute of the nonant columns would do), and
   `solve()` writes `numeric_debug.lp` / `model.ilp` to the working directory.

### 3.6 Question 1b: does Gurobi keep anything between solves?

The model object persists in the interface between passes, and a W change is
an objective-only change. Checked with gurobipy (same library as the C++ API),
Gurobi 12.0.2, a 60-binary toy instance, solve, change the objective, solve
again:

- `Loaded MIP start from previous solve`: the previous incumbent is reused as a
  MIP start (it stays feasible, since only the objective changed).
- Root cuts are regenerated and the search starts a new tree; no cuts or nodes
  carry over.

On sslp and uc (below) a live model and a reloaded model given the previous
solution as a MIP start do exactly the same number of simplex iterations, so
Gurobi does not reuse the LP basis for a MIP re-solve either. Persistence buys
the incumbent, and nothing else we can measure. Section 4 asks whether we can
carry cuts ourselves.

**sslp_15_45_10** (2026-12-10). A serial PH run (rho 10, 30 iterations) gave
each scenario's W sequence. Each scenario's Lagrangian subproblem (705
variables, 690 binary, 60 rows) was then re-solved at each of the 30 W
changes, three ways, with Gurobi 12.0.2, `Threads=1`, `MIPGap=1e-4`:

| method | Gurobi work, 300 re-solves | solve time (s) | nodes | simplex iterations |
|---|---|---|---|---|
| warm: one live model, objective updated | 39.9 | 40.2 | 111,820 | 1,498,370 |
| cold: read from MPS for every W | 44.2 | 44.1 | 123,038 | 1,638,940 |
| cold + previous solution as MIP start | 39.9 | 40.1 | 111,820 | 1,498,370 |

- Warm and cold-plus-start have the same node and simplex counts, exactly.
  Everything a live model gains is the MIP start.
- The gain is about 10% in total and uneven per re-solve: median ratio to
  cold 0.94, quartiles 0.77 and 1.09; faster in 60% of re-solves.
- Reading a model from MPS took 0.4 ms, against about 0.13 s per solve.
- All three methods agreed on the objective to 6e-9 relative.

**uc, 5 scenarios** (`examples/uc`, 5scenarios_r1; 2026-12-10). Serial PH
with uc's own rho setter (`_rho_setter`), 10 iterations. A subproblem has
54,757 variables (20,318 binary), 62,377 rows and 4,080 nonants; W was
nonzero on 170 to 300 of them, with |W| up to about 7. Same three methods and
settings:

| method | Gurobi work, 50 re-solves | solve time (s) | nodes | simplex iterations |
|---|---|---|---|---|
| warm: one live model, objective updated | 72.4 | 37.8 | 50 | 241,525 |
| cold: read from MPS for every W | 78.1 | 40.3 | 50 | 282,209 |
| cold + previous solution as MIP start | 68.5 | 36.1 | 50 | 241,525 |

- Every solve finished at the root node.
- Warm and cold-plus-start again have the same simplex count, exactly. Here
  cold-plus-start used less Gurobi work than warm (68.5 against 72.4) for the
  same iterations; I do not know why.
- Against cold, both were faster in every re-solve: work ratio median 0.95
  for warm and 0.90 for cold-plus-start.
- Reading a model from MPS took 88 ms (a 35 MB file), against about 0.75 s
  per solve.
- The methods agreed on the objective to 8e-5 relative (within the 1e-4 gap).

For section 3.2: on both instances, a model reloaded with its saved incumbent
solves as fast as a live one, so the cost of not holding a model is the
reload itself. On sslp that is negligible; on uc it is about 12% of a solve.
So the held set should favor the subproblems that are slowest to reload
relative to their solve time; the warm-start gain does not distinguish them.
Still to do: a uc case whose solves go past the root.

**CPLEX and Xpress** (2026-12-10), same W sequences, same three methods, one
thread, relative gap 1e-4. CPLEX 22.1.1 full edition; Xpress 10.0.0
community edition, so sslp only (uc is over its size limit; Xpress on uc
needs the cluster). Work is CPLEX deterministic ticks or Xpress work units,
not comparable across solvers. Median per-re-solve work ratio against cold:

| solver, instance | warm / cold | cold + start / cold | nodes (warm, cold, cold + start) |
|---|---|---|---|
| CPLEX, sslp (300 re-solves) | 0.88 | 0.95 | 263,556; 292,617; 273,614 |
| CPLEX, uc (50 re-solves) | 0.70 | 0.68 | 0; 0; 0 (all at the root) |
| Xpress, sslp (300 re-solves) | 0.99 | 1.01 | 56,067; 57,218; 48,121 |

- CPLEX keeps every earlier solution as a MIP start: the live model held 2
  to 27 of them before a re-solve. On sslp that pool beats the single saved
  incumbent (0.88 against 0.95). On uc both save about 30%, much more than
  with Gurobi (about 5 to 10%).
- On uc, CPLEX warm and cold-plus-start have the same simplex count, exactly,
  as with Gurobi: no LP basis reuse.
- Xpress gains nothing measurable on sslp either way.
- Reading a uc model from MPS took CPLEX 139 ms, against about 0.7 s per
  solve (Gurobi: 88 ms against 0.75 s).

So the conclusion for section 3.2 holds for CPLEX with one change: saving
only the last incumbent loses CPLEX's pool of earlier ones, which mattered on
sslp. The per-subproblem record could keep the last few incumbents.

## 4. Question 2: root-node cuts under a new W

Write the subproblem as
$L_s(W_s) = \min_{x \in X_s} f_s(x) + W_s^\top x_N$, where $x_N$ are the
nonants and $X_s$ is the feasible set of subproblem $s$. W enters only the
objective.

**Feasibility cuts need no update.** An inequality valid for $X_s$ (or for
$\mathrm{conv}(X_s)$) is valid for every W, because the feasible set does not
change. The root LP with those cuts gives a valid lower bound on $L_s(W')$ for
any $W'$. What changes is how *useful* the cuts are: cuts that were tight near
$x^*(W)$ may be slack near $x^*(W')$. As W settles they should be reused more.

**Cuts that are not valid under a new W** are those that use the objective:

- objective cutoff and anything derived from an incumbent value;
- reduced-cost fixing and bound tightening from reduced costs;
- presolve dual reductions (Gurobi `DualReductions`, the analogous CPLEX and
  Xpress settings);
- symmetry reductions computed for the objective at W (W can break or create
  symmetry among variables).

Valid under any new W: cuts and reductions that use only the constraints, and
bound tightening from the hub (it shrinks the feasible set).

**Where the cuts would come from** (all to verify):

- From the solver. I do not know of a Gurobi or CPLEX API that returns the root
  cuts it generated; Xpress has cut-pool routines that may. If a solver can
  give its root model with cuts, dual reductions have to be off for it to be
  reusable.
- COIN-OR Cgl (Cut Generation Library). A C++ library of separators (Gomory,
  MIR, knapsack and flow covers, lift-and-project, clique, probing, and
  others) that work on an LP relaxation through COIN-OR's Osi solver
  interface, usually with Clp as the LP solver. It is C++, so it fits the
  dispatcher: read a subproblem's MPS file into Osi/Clp, solve the root LP,
  separate, add the cuts, repeat, and keep each subproblem's cut set between
  passes. The root LP with its cuts also gives the duals that the LP-dual
  transfer of section 5 needs. Any generator that reads an objective cutoff
  from the solver (CglProbing can) has to run without one, or its cuts are
  valid only for the W they were made at. License EPL-2.0. Not installed in
  the mpisppy12 environment. To verify: which generators use the objective,
  and how close Cgl's root bound gets to the MIP solver's root bound.
- Our own separation on the root LP, if Cgl does not serve. Work, and
  probably weaker than the solver's.
- Not carrying cuts at all and relying on section 5's bound transfer.

## 5. Bound transfer between W values

Phase 1 (decided): the box transfer below, and only that. The LP-dual form
after it needs a root LP we solve ourselves, so it waits on section 4.

This is what makes skipped hub iterations, and partial passes, cheap to bound.

Let $\underline{L}_s(W)$ be any valid lower bound for subproblem $s$ at $W$
(a MIP best bound, for instance) and let $l \le x_N \le u$ hold on $X_s$.
For any $W'$ and $x \in X_s$,
$f_s(x) + W'^\top x_N = f_s(x) + W^\top x_N + (W' - W)^\top x_N$, so

$$
L_s(W') \ \ge\ \underline{L}_s(W) + \sum_{i \in N}
\min\{(W'_i - W_i)\,l_i,\ (W'_i - W_i)\,u_i\}.
$$

It needs finite nonant bounds (binary nonants are fine) and no solve. Its
quality falls with $\|W' - W\|$ and with the width of the bounds.

A tighter version uses a dual solution $y$ of the root LP (with any cuts of
section 4) at $W$: with reduced costs $d(W') = c + W' - A^\top y$, the bound is
$b^\top y + \sum_j \min_{x_j \in [l_j, u_j]} d_j(W') x_j$, and only nonant
columns change $d$. It equals the root LP value at $W' = W$. This is the box
underestimator of `certified_outer_bound`. It needs a root LP we solve
ourselves, since a MIP solve does not return root duals with cuts.

Uses:

- **Skipped hub iterations.** Any hub W can be bounded from the last pass in a
  few vector operations per subproblem.
- **Mixed passes.** A pass's bound can combine subproblems solved at the new
  $W'$ with subproblems still only solved at an older $W$, each term
  transferred to $W'$. Every term is a lower bound on $L_s(W'_s)$, so the sum
  is valid when $\sum_s p_s W'_s = 0$. This allows a bound to be reported
  before the pass ends; that early bound is in phase 1 (decided). It would also let idle workers start the next W on
  finished subproblems (pipelining); that is not in phase 1 (decided): in
  phase 1 a pass is one W, and workers wait for the next pass.

## 6. Looking ahead: sampled bounds (MRP)

In the multiple replication procedure (`doc/designs/mrp_generic_design.rst`)
the lower-bound side is the average over replications of sample-problem
values. Replications are independent, so each is a natural unit for the same
dispatcher, with more units than ranks. For MIPs, a replication must report a
best bound, not an incumbent value. A Lagrangian bound with any W satisfying
$\sum_s p_s W_s = 0$ over the sample is also below the sample problem's value,
so it keeps the gap estimator conservative, at the price of a looser
estimate. (Where W for new sampled scenarios would come from is an open
question; W = 0 gives the wait-and-see bound.)

## 7. Looking ahead: runs without Pyomo models

Today every cylinder builds a full Pyomo model for every subproblem
(question 1 in section 8). Because the C++ reads MPS/JSON files, a run whose
input is a file directory (`--mps-files-directory`) need not.

**The FW-APH hub.** What `mpisppy/opt/aphfw.py` does with its Pyomo models,
apart from writing the files:

| hub use of Pyomo | needs the full model? |
|---|---|
| writing the MPS/JSON/rho files | no, when the input is already a file directory |
| `_sync_cpp_to_pyomo`: x, W, xbar and rho from the C++ into the nonants, for extensions | no; a skeleton has the nonants |
| `_push_bounds_to_cpp`: nonant bounds and fixings (e.g. `ReducedCostsFixer`) to the C++ | no, but the skeleton needs the nonant bounds, which the agnostic skeleton does not carry; they could be read from the MPS file |
| `_write_back_to_pyomo`: the final x, for the denouement and objective evaluation | yes, for a user `scenario_denouement` and for objective values computed in Pyomo; without a full model those come from the C++ |
| `rho_setter`, CoeffRho, grad-rho, sensi-rho | they read the full model (cost coefficients) or solve with Pyomo; per-nonant rho from `_rho.csv`, as `mps_module` reads it, would replace them |

So a hub built on skeletons (as in the agnostic driver) is plausible when the
input is a file directory and the run uses neither those rho setters nor
extensions that read the whole model.

**The spokes.** Each spoke builds its own models, so a run without Pyomo
needs every spoke to work from the files too:

- Lagrangian: the dispatcher of section 3.
- xhat spokes: evaluating a candidate is a pass with the nonants fixed (end of
  section 3.4), so the same C++ could do it.

## 8. Questions for DLW

Decided:

- Capacity means both cores (K) and memory (M); section 3.2.
- Static ownership first; section 3.3.
- The unit of work is a subproblem (a scenario or a proper bundle); section 1.
- The box bound transfer is in phase 1; the LP-dual form is not; section 5.
- No pipelining in phase 1: a pass is one W; section 5.
- Bundle files (tried 2026-12-10, farmer with integers, 6 scenarios, 3 per
  bundle). `write_scenario_files` writes one MPS/JSON set per bundle; the
  JSON lists the bundle's ROOT nonants, which are the first scenario's
  copies (`scen0_...` in one bundle, `scen3_...` in the other), in the same
  order in every bundle, with the bundle's probability (0.5). The MPS solved
  by gurobipy matched the Pyomo bundle model to round-off at W = 0 and at two
  random W placed on those nonants. W can therefore be matched by position,
  not by name. One defect: `generic_cylinders --write-scenario-lp-mps-files-dir`
  with `--scenarios-per-bundle` fails in `SPBase._verify_nonant_names`,
  because `write_scenario_lp_mps_files_only` does not forward
  `turn_off_names_check` (the bundle-pickling path does). The test ran with
  that option injected. Fixed by PR #979, merged 2026-12-10 (cc1d0783).
- The early bound (reported before a pass ends, by box transfer for the
  subproblems not yet solved at the pass's W) is in phase 1; section 5.

Open:

1. Who writes the MPS/JSON files: the spoke from its Pyomo models (it then
   drops them), or a separate step before the run? Kept open on purpose.
   Notes (2026-12-10, no decision):
   - Today `generic_cylinders` always builds a full Pyomo model for every
     subproblem on every cylinder: each input path goes through a
     `scenario_creator` that returns a Pyomo `ConcreteModel` (a model module;
     `--mps-files-directory`, via `mps_reader.read_mps_and_create_pyomo_model`;
     `--smps-dir`; unpickled scenarios or bundles). The FW-APH hub also builds
     them, then writes its MPS files from them.
   - `--mps-files-directory` reads the same `{name}.mps` + `{name}_nonants.json`
     (+ optional `_rho.csv`) set that `--write-scenario-lp-mps-files-dir`
     writes and the dispatcher would read. When the user's input is that
     directory, nobody has to write files; the dispatcher can read the
     input.
   - The agnostic driver (`mpisppy/agnostic/agnostic.py`, not
     `generic_cylinders`) shows that the cylinder machinery does not need the
     full model: for an AMPL, GAMS or gurobipy guest it builds a skeleton
     Pyomo model with only the nonant `Var`s, a zero objective (for the sense,
     and for W and prox terms), the tree node list and the probability. A
     dispatcher spoke could build the same skeleton from each JSON file, so
     `W_from_flat_list`, the communicators and the hub's W layout work
     unchanged, and all N_r skeletons fit in memory even when M < N_r.
   - When the input is a model module, someone has to build each Pyomo model
     once to write its files. A spoke that builds, writes and drops one model
     at a time keeps its memory peak at one model (question 2). The hub
     builds the full models anyway, so it could write them instead.

2. With M < N_r, does the spoke build every Pyomo model at startup at all?
   Tied to question 1.

## 9. Things to measure before committing to details

- Warm-start behavior (3.6) on an instance whose solves go past the root
  node, and Xpress on uc (cluster). Gurobi and CPLEX done on sslp and uc;
  Xpress on sslp.
- Cost of reloading a model from MPS versus solving it, and how much of a
  warm start survives a reload with the saved incumbent and basis. These
  choose the held set (3.2).
- Quality of the box transfer (section 5) along a real PH run: transferred
  bound versus a fresh solve, iteration by iteration.
