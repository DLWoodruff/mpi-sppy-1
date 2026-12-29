# Outer-bound dispatch: a subproblem dispatcher for the Lagrangian bound

Status: draft, high-level issues first. Branch `outer-bound-dispatch-design`
(DLWoodruff/mpi-sppy-1, off Pyomo/mpi-sppy `main` at aae36546).

Scope for now: the Lagrangian outer bound, with MIP subproblems. Other outer
bounders, and the stochastic (sampled) bounds of section 6, come later.

## 1. Goal

A Lagrangian spoke today solves every one of its scenarios, at one W, on every
pass, and each rank must hold all of its scenarios as live Pyomo models with
live solver instances. The number of ranks given to the spoke therefore sets
both its memory and its concurrency, and every pass ends with the slowest
rank. We want a spoke where:

- any rank can solve any subproblem, so ranks that run out of work take it
  from ranks that have not (dispatch across ranks);
- a rank can have more subproblems than it can solve at once (and, possibly,
  more than it can hold in memory at once);
- a parameter sets the number of simultaneous solves on a rank;
- all ranks solve for the same W, and keep dispatching until every subproblem
  has a bound at that W, then report one bound;
- hub iterations that arrive while a pass is running are skipped (they get no
  bound of their own; section 5 gives a cheap bound for them, in phase II);
- the same code runs on one rank and on up to about 10,000.

The case DLW has in mind: 2 to 4 simultaneous solves on a rank, and about
twice that many subproblems per rank. The arithmetic in section 3.4 uses 4
and 8.

The unit of work is a *subproblem*: a scenario, or a proper bundle when the
run uses bundles. From section 3 on, "subproblem" means that unit.

The dispatch would be written in C++, borrowing the solver layer from
`mpisppy/aphfw_cpp`, but much simpler than the FW-APH group controller: no
Frank-Wolfe, and MPI calls on one thread only (section 3.5).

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

A *pass* is one W (one accepted hub `write_id`) and every subproblem of the
cylinder. A pass ends when each subproblem has a bound at that W (a solver
best bound, possibly from a stopped solve). Each rank sums
$p_s \underline{L}_s(W_s)$ over the subproblems it solved, whichever rank they
belong to, with $p_s$ their probabilities; one Allreduce of those partial sums
over the cylinder gives the bound to send.

At the start of a pass all ranks accept the same W, which the existing
collective read already guarantees (section 2.2). Each rank copies the W of
its home subproblems (section 3.3) into storage the pass owns, so a read for
the next pass cannot overwrite it, and other ranks can read it from there
(section 3.4).

### 3.2 Within a rank

A rank's capacity is limited by both cores and memory, and there are two
parameters:

- **K**, simultaneous solves on a rank (worker threads). With solver threads
  per solve, K times that is the core budget; it has to fit under
  `--max-solver-threads`. Memory limits K too: each running solve needs
  memory beyond its model, for its search tree and cuts.
- **M**, models held in memory on a rank, K ≤ M.

A rank holds models for at most M of its home subproblems. Any other
subproblem it solves, its own or one taken from another rank, is loaded from
its MPS file when claimed and dropped after. To keep a reload from being a
cold start, every subproblem has a small *record*, kept by its home rank
(section 3.4):

- the last incumbent, or the last few: CPLEX gains from several (section 3.7);
- the last bound, with the W it was for (for section 5, in phase II);
- an exponentially weighted moving average of its solve time (the weight is
  left to the implementation), for the dispatch order (section 3.3).

On sslp and uc the incumbent is all a live Gurobi model gains over a reloaded
one (section 3.7), so no basis is kept.

Which models to hold. Every pass visits every subproblem once, in a cycle,
and least-recently-used eviction misses on every access of a cyclic pattern.
So instead: hold a fixed set of M − K home subproblems for the whole run, and
stream the rest through the remaining K slots. The held set should be the
subproblems that gain most from staying loaded. With the incumbent saved, that
gain is the reload time (section 3.7), so: the subproblems with the largest
reload time relative to their solve time. Both are measured during the first
passes; the held set could be chosen after pass 1 and left fixed, or revised
now and then.

### 3.3 Across ranks: full dispatch

Handing out independent tasks of uneven length to many processes is an old
problem, studied as self-scheduling and as work stealing:

- **Self-scheduling.** The tasks are in a fixed order and there is one shared
  counter; a free process atomically takes the next index. Variants hand out
  chunks that shrink as the queue empties (guided self-scheduling,
  Polychronopoulos and Kuck, 1987; factoring, Hummel, Schonberg and Flynn,
  1992). In MPI-3 the counter is one `MPI_Fetch_and_op` on a window. Two
  ranks can never take the same index, so nothing has to be broadcast and no
  solve has to be killed for a collision.
- **Work stealing.** Each process works from its own queue; one that runs out
  takes work from the queue of a randomly chosen victim (Blumofe and
  Leiserson, 1999). Dinan et al. ("Scalable work stealing", SC09) did this
  with one-sided communication (ARMCI) on up to 8,192 processors; ADLB
  (Lusk, Pieper and Butler, 2010) is an MPI library for the same task-pool
  model. Hierarchical
  variants steal inside a node before going to other nodes.
- **Master-worker.** One process hands out all the work; Linderoth and Wright
  (2003) ran the L-shaped method and a trust-region method this way on a
  computational grid (Condor). At
  10,000 ranks the master would see every claim.

DLW's two starting ideas map onto these. Idea 1 (each rank picks its next
subproblem itself and broadcasts the pick; on a collision the higher rank
kills its solve) becomes self-scheduling: an atomic claim replaces the
broadcast and the kill. Idea 2 (groups of subproblems assigned to groups
of ranks) becomes the hierarchy below.

Proposed:

- **Home.** Each subproblem has a home rank: the rank that reads its W from
  the hub, as the spoke's scenario ownership does now (including
  `--lagrangian-rank-ratio`). The home rank keeps the subproblem's record and
  its W for the pass (section 3.4), and holds its model if it is in the held
  set. Homes do not move, so the hub read is unchanged.
- **Pods.** Ranks are grouped into *pods*: the ranks of a pod claim one
  another's subproblems before they steal from other pods. ("Cluster" in
  this document means the computer.) By default a pod is the ranks on one
  compute node (`MPI_Comm_split_type` with `MPI_COMM_TYPE_SHARED`), since
  they share memory and node-local storage; an option sets a pod size
  instead. A pod's subproblems are its ranks' home subproblems.
- **Claims.** Each pod has a claim counter and a list of its subproblems in
  claim order, both hosted by one of its ranks in an MPI window over the
  cylinder. At the start of a pass the list is written and the counter set
  to zero (section 10.4). A claim is one atomic `MPI_Fetch_and_op` that adds
  1 to the counter and returns its old value *i*. If *i* is below the
  pod's subproblem count, the claimer solves entry *i* of the list;
  otherwise the pod has nothing left. Each value goes to exactly one
  claimer, so no two ranks solve the same subproblem, and a claim is one
  operation however late in the pass it comes.
- **Order inside a pod.** The list is sorted by expected solve time (the
  moving average in its record), longest first, so the slow ones do not
  form the tail. Whether the rank holds its model plays no part: estimates
  are never equal, so a tie-break would never apply, and a rule preferring
  held models within one standard deviation lost on sslp (section 3.9).
- **An alternative: a claim flag per subproblem**, set with an atomic
  `MPI_Compare_and_swap`. A rank could then try subproblems in any order of
  its own, for example its held models first, and correctness would not
  depend on that order. The cost is a scan: late in a pass, a rank tries
  flags that are already set, one remote operation each, before it finds a
  free one. Not chosen (2026-12-17), since no decided rule needs a rank's
  own order; it is the way to go if one does.
- **Steals across pods.** When a pod has nothing left to claim, its
  ranks try other pods, chosen at random, with the same atomic claim. A
  thief reads the subproblem's W and record from the home rank, loads the
  model from its MPS file, adds the bound to its own partial sum, and writes
  the new incumbent, bound and solve time back to the home record.
- **End of a pass.** A rank whose pod has nothing left to claim, whose
  own solves are done, and that has found every other pod empty enters an
  `MPI_Iallreduce` of its partial sum, and keeps calling MPI until it
  completes, so others can still claim from the counter it hosts. A pod
  found empty is not tried again in the same pass, so a rank makes at most
  one failed claim per pod. Stopping after a set number of failures was
  considered and dropped (2026-12-19): when a few pods have most of the
  work, ranks give up before they find them (section 3.9).
  Every subproblem is solved exactly once: each pod claims all of its own
  subproblems before its ranks stop, and each claimer finishes its solve
  before it enters the reduction. Failed steals cost time, never
  correctness.
- **MPI progress.** A claim is a passive-target RMA operation on a window
  hosted by a rank that is busy solving. Issue #869: with MS-MPI, and with
  MPICH without `MPICH_ASYNC_PROGRESS=1`, such an operation can wait until
  the host makes an MPI call. The dispatching thread (section 3.5) therefore
  calls MPI (`MPI_Win_flush` or a test) while it waits on its workers.

A pod could also take subproblems from other pods in advance, by
assigning homes longest-processing-time-first from the moving averages
(Graham, 1969) instead of using the hub's layout. That moves records and
models, and changes what each rank reads from the hub. Not done: homes stay
fixed and steals do the balancing (section 8).

References for this section:

- Blumofe, R. D. and Leiserson, C. E. Scheduling multithreaded computations
  by work stealing. *J. ACM* 46(5):720-748, 1999. doi:10.1145/324133.324234
- Dinan, J., Larkins, D. B., Sadayappan, P., Krishnamoorthy, S. and
  Nieplocha, J. Scalable work stealing. *SC '09*, 2009.
  doi:10.1145/1654059.1654113
- Graham, R. L. Bounds on multiprocessing timing anomalies. *SIAM J. Appl.
  Math.* 17(2):416-429, 1969. doi:10.1137/0117039
- Hummel, S. F., Schonberg, E. and Flynn, L. E. Factoring: a method for
  scheduling parallel loops. *Commun. ACM* 35(8):90-101, 1992.
  doi:10.1145/135226.135232
- Linderoth, J. and Wright, S. Decomposition algorithms for stochastic
  programming on a computational grid. *Comput. Optim. Appl.* 24:207-250,
  2003. doi:10.1023/A:1021858008222
- Lusk, E., Pieper, S. C. and Butler, R. More scalability, less pain.
  *SciDAC Review* 17:30, 2010.
- Polychronopoulos, C. D. and Kuck, D. J. Guided self-scheduling: a practical
  scheduling scheme for parallel supercomputers. *IEEE Trans. Comput.*
  C-36(12):1425-1439, 1987. doi:10.1109/TC.1987.5009495

### 3.4 Where the data lives

| data | changes | kept in |
|---|---|---|
| MPS and nonant JSON files | never (written once) | written to the shared filesystem, one flat directory as `write_scenario_files` writes it; at startup each pod copies its own subproblems' files to node-local storage and reads only from there after that |
| the pass's W and nonant bounds for a subproblem | every pass | memory of the home rank, in a window; a thief reads them with `MPI_Get` |
| the record (incumbents, last bound and its W, moving average of solve time) | after every solve of the subproblem | memory of the home rank, in a window; a thief writes it back with `MPI_Put` |
| live solver models | - | the rank that holds them |

Why a thief has to read W from the home rank: no rank can hold every
subproblem's W. With uc's 4,080 nonants and 80,000 subproblems (10,000 ranks
with 8 each), that is 326 million doubles, 2.6 GB, per rank.

Why the record is not kept in files: it changes after every solve. A uc
incumbent is 54,757 doubles (438 KB). With 4 solves at a time per rank and
about 0.75 s per solve, writing it after every solve is 2.3 MB/s per rank, or
23 GB/s from 10,000 ranks to the shared filesystem, plus the reads. A restart
needs the records only when checkpointing is on, and the checkpoint code
would write them then. One subdirectory per subproblem would add 80,000
directories without changing any of this. One per pod would tie the
layout to node counts, which can change between runs.

**What reloading from MPS costs, against keeping the model in memory.**
Measured on one machine (section 3.7):

- sslp: reading a subproblem took 0.4 ms against about 0.13 s per solve
  (0.3%).
- uc: 88 ms (Gurobi) and 139 ms (CPLEX) against about 0.75 s and 0.7 s per
  solve (12% and 20%).
- Given its saved incumbent, a reloaded model solved as fast as a live one
  with Gurobi on both instances and with CPLEX on uc. CPLEX on sslp lost its
  pool of earlier solutions: work ratio to cold 0.95 against 0.88.

Those reads were from a local disk; whether the file was in the page cache
was not recorded. Not measured: reads from a parallel filesystem while many
ranks read at once. If every uc solve reloaded from the shared filesystem,
each solve slot would read 35 MB per 0.75 s, about 47 MB/s, and 4 slots on
each of 10,000 ranks would need 1.9 TB/s. So on a supercomputer, reloads
come from node-local storage: the shared filesystem is read once, at
startup, when each pod copies its own files (8 subproblems at 35 MB is
280 MB per rank for uc). That covers every reload inside a pod: the held
set, the subproblems streamed through the other slots, and claims between
ranks of a node.

A steal across pods needs a file the thief's node did not copy. The
thief reads it from the shared filesystem. Steals are a small share of all
solves, so the load is that share of the 1.9 TB/s above, and the end-of-run
statistics (section 3.8) count them. If the cluster runs show filesystem
load, the home pod could send the file's bytes over MPI instead. Giving
each pod buddy pods whose files it also copies was considered and
dropped: node storage grows by one pod's files per buddy, and steals
are limited to the buddies.

Node-local storage may be a disk or, on nodes without one, a RAM filesystem
(`/dev/shm`), which takes memory away from the M held models.

### 3.5 Python and C++ split

Proposed: the spoke stays a Python class (communication with the hub,
`update_Ws`, `send_bound`, the kill signal), and calls C++ through pybind11
for the pass, releasing the GIL while it runs. The C++ gets the cylinder
communicator from mpi4py and does the dispatch MPI of section 3.3 (claims,
steals, the gets and puts of section 3.4, the final `MPI_Iallreduce`). All of
those calls are made by one thread, the calling thread, which hands
subproblems to K worker threads that only solve. So the C++ needs only
`MPI_THREAD_FUNNELED`, the level that matters on clusters that do not offer
`MPI_THREAD_MULTIPLE` (issue #860). This is still much simpler than
`FWAPH/groupController.hpp`, which overlays asynchronous MPI on its worker
threads.

The kill signal maps onto what is already there: `SolverInterface` has an
abort flag and `interruptSolve()`, callable from another thread. While the
calling thread is in C++, something has to check the hub's kill flag: a call
back into Python from the dispatching thread now and then, or a read of the
flag from C++.

What C++ buys over the current Python spoke is (a) several solves at once on a
rank without the GIL and (b) no Pyomo models on the spoke ranks. Persistence
alone is not a reason: the Python spoke with `gurobi_persistent` already keeps
its gurobipy models between passes.

Nonant ordering: the hub's flat W list must be mapped to the nonant order in
each subproblem's JSON file. `mpisppy/opt/aphfw.py` already does this for
FW-APH. For bundles, the files are written per bundle (section 8).

A pass need not change W. If it instead sets each subproblem's nonant bounds
to a candidate $\hat{x}$ (W off), the same pass evaluates that candidate: the
work an xhat spoke does today in Pyomo. So the C++ could serve both bounds,
with the pass's change to the subproblems as its input. Section 7.

### 3.6 Question 1a: does the aphfw_cpp solver layer fit?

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
   worker. Decided instead (2026-12-17): one environment per held model and
   one per streaming slot, so no held model is tied to a worker (section
   10.5). For Gurobi only (2026-12-18, section 8).
4. **A timed gap rule in C++.** Done as a C++ callback it costs no Python per
   invocation. Needs a callback in each solver child. Phase II (decided
   2026-12-17), with item 2, which only the timed gap rule needs.
5. Smaller: `fullObjectiveRebuild()` rebuilds the whole objective for a W-only
   change (setting the `Obj` attribute of the nonant columns would do), and
   `solve()` writes `numeric_debug.lp` / `model.ilp` to the working directory.

### 3.7 Question 1b: does Gurobi keep anything between solves?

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

### 3.8 Statistics reported at the end of a run

Decided (section 8). Each rank keeps counters and summed
times in the C++ (no MPI during the pass for these). At the end of the run
they are reduced over the cylinder (sum, and min and max over ranks) and
printed once by the spoke's rank 0.

| group | statistic |
|---|---|
| passes | passes completed; hub W values skipped; pass wall time (min, mean, max) |
| balance | worker utilization: total solve time / (K × ranks × total pass time); tail per pass, from the first rank finding nothing to claim to the end of the pass (mean, max) |
| steals | attempts and successes; a success is a stolen file read from the shared filesystem: count, bytes and read time |
| models | solves on a held model; reloads from node-local storage (count, read time) |
| solves | by outcome: finished to gap; stopped with an incumbent; stopped with none (bound only); interrupted by the kill signal; failed |
| startup | time the hub spent writing files, if it wrote them; time and bytes to copy files to node-local storage; solver environments made, and the time to make them |
| MPI | time per claim (one `MPI_Fetch_and_op`), mean and max: long claims are the stall of issue #869 |

One option also writes one row per pass, and another one row per solve
(subproblem, pass, rank, solve time, held or reloaded or stolen). The
per-solve rows are what the simulation in section 9 needs; at 80,000
subproblems they are 80,000 rows per pass, so they are off by default.

### 3.9 Simulated passes: the claim order (2026-12-17)

A discrete-event simulation of passes, driven by measured solve times,
compared orders in which a free worker slot claims work. Data: the
Lagrangian re-solves of section 3.7, collected again (sslp_15_45_10, 10
scenarios at 30 W from serial PH; uc, 5 scenarios at 10 W; Gurobi 12.0.2,
one thread, gap 1e-4), each as a live model and as a reload from MPS with
the previous solution as MIP start. They matched the earlier numbers: sslp
0.14 s mean and 0.09 s median per solve; uc 0.73 s, MPS read 76 ms median.

Setup: 10,000 ranks, 8 subproblems per rank, K = 4, all home models held,
pods of 32 ranks unless stated. Assumptions, all of which the results
depend on:

- Subproblem $j$ repeats the measured time sequence of a randomly chosen
  scenario, times $e^{\sigma Z_j}$ with $Z_j$ standard normal and fixed for
  the run. $\sigma = 0$ uses the measured times only; with 10 (sslp) or 5
  (uc) scenarios behind 80,000 subproblems that is little spread.
  $\sigma = 1$ is a sensitivity case, not a measurement: then one long
  subproblem sets the pass time.
- A held model solves in its measured live-model time. Any other solve costs
  the measured MPS read plus the measured reload time, and a stolen file is
  read as fast as a local one (the shared filesystem was not measured).
- Claims and steals take no time. A slot that fails 3 random steals idles
  until the pass ends. (The design has no such limit; see the end of this
  section.)
- Estimates are exponentially weighted with weight 0.3.

Orders compared:

- *static*: each rank solves only its own subproblems, longest first;
- *longest-first*: the pod's longest unclaimed subproblem, then steals
  (section 3.3);
- *owner-first*: a rank's own subproblems longest first, then the pod's
  longest, then steals (the usual work-stealing order);
- *affinity*: longest-first, but a rank skips a subproblem whose home rank
  has a free slot;
- *reload-aware*: affinity, and a rank takes the pod's subproblem $u$
  over its own longest $h$ only if $\mu_u - \mu_h$ exceeds $u$'s reload
  cost.

Pass time divided by its lower bound (the larger of total solve time over
all slots and the longest single solve), passes after the first:

| case | static | longest-first | owner-first | affinity | reload-aware |
|---|---|---|---|---|---|
| sslp, measured | 1.98 | 1.10 | 1.33 | 1.20 | 1.20 |
| uc, measured | 1.055 | 1.10 | 1.055 | 1.09 | 1.09 |
| sslp, $\sigma = 1$ | 1.000 | 1.015 | 1.000 | 1.000 | 1.000 |
| uc, $\sigma = 1$ | 1.000 | 1.062 | 1.000 | 1.000 | 1.000 |

- Dispatch matters most when solve times vary and reloads are cheap: sslp
  goes from 1.98 to 1.10. When times are even and a reload costs about 10%
  of a solve (uc), static ownership is already at 1.055, and every order
  that moves subproblems off their home rank loses 3 to 5%.
- No order tested is best in every case. Longest-first loses up to 6%
  (uc, $\sigma = 1$: the longest subproblem goes to a rank that must reload
  it); affinity and reload-aware lose up to 9% (sslp, measured: 1.20
  against 1.10); owner-first loses 21% on sslp.
- A rule preferring a rank's held model when the two means differ by at
  most one standard deviation of their difference, added to longest-first:
  sslp 1.10 to 1.18 (worse), uc 1.10 to 1.08 (better). It does not use the
  reload cost, which is what decides whether preferring a held model pays.
  Dropped (section 8).
- Pod size, longest-first with steals, sslp measured: 1.48 with one rank
  per pod, 1.19 with 8, 1.10 with 32. Steals across pods add
  little once pods are large: 1.111 without them and 1.096 with them at
  32 ranks; 1.22 and 1.19 at 8.
- The first pass has no estimates. Against total solve time over all
  slots it took 1.53 to 1.58 on sslp and 1.08 to 1.16 on uc, depending on
  the order.

How long a rank looks for work in other pods was simulated separately
(2026-12-19): 10,000 ranks in pods of 32, 4 solves at a time, 40 subproblems
per rank, 0.02 ms per claim at another pod, lognormal solve times, and made-up
differences between pods. Pass time divided by the same lower bound, by the
number of failed steals in a row after which a rank stops:

| work in the pods | 3 | 10 | 30 | no limit |
|---|---|---|---|---|
| even | 1.10 | 1.10 | 1.10 | 1.10 |
| half the pods have 1.5 times as much | 1.24 | 1.20 | 1.20 | 1.20 |
| 1 pod in 10 has 3 times as much | 2.48 | 1.64 | 1.36 | 1.36 |
| 1 pod in 30 has 8 times as much | 1.93 | 1.43 | 1.04 | 1.04 |

- With 8 subproblems per rank the limit made no difference: the longest
  solve set the pass time.
- With no limit each rank makes about 312 failed claims per pass. At 0.2 ms
  per claim that added less than 1% to the pass. Many ranks claiming from
  one counter at once was not simulated.
- If failed claims prove expensive on a cluster, ranks can share a list of
  the pods that still have work: simulated, that did about as well as no
  limit with almost no failed claims.

The claim time itself (section 9) was measured only on one machine:
OpenMPI 5.0.11, 4 ranks on one node, shared-memory window. A claim took
0.6 µs median whether the hosting rank waited in MPI, computed without MPI
calls, or polled every 5 ms: no stall, as expected inside one node. That
measurement used `MPI_Compare_and_swap`, from before the claim counter was
chosen; `MPI_Fetch_and_op` is the same kind of single atomic operation. The
cluster runs across nodes are still to do.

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

Phase II (decided 2026-12-17): the box transfer below and its two uses,
bounds for skipped hub iterations and mixed passes. Phase 1 reports a bound
only when a pass ends. The LP-dual form after the box transfer needs a root
LP we solve ourselves, so it waits on section 4.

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
quality degrades with $\|W' - W\|$ and with the width of the bounds.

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
  before the pass ends (the early bound). It would also let idle workers
  start the next W on finished subproblems (pipelining); that is not in
  phase 1 (decided): in phase 1 a pass is one W, and workers wait for the
  next pass.

Notes for phase II. With dispatch across ranks, a subproblem may have been
solved by a rank other than its home, so the early bound would be summed by
home rank: each home rank contributes one term per home subproblem, the bound
at $W'$ if any rank has solved it there (a thief writes it into the home
record), otherwise its last bound transferred to $W'$. Nothing is counted
twice. Each rank would start non-blocking reduction number $k$ when its own
clock passes the pass start plus $k\Delta$, with $\Delta$ an option; no rank
waits for it, and it completes when the last rank arrives.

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
(section 8 says when the hub writes the files instead). Because the C++ reads MPS/JSON files, a run whose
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
  section 3.5), so the same C++ could do it.

## 8. Questions for DLW

Decided:

- Capacity means both cores (K) and memory (M); section 3.2.
- Full dispatch across ranks: any rank can solve any subproblem
  (2026-12-16); section 3.3.
- The unit of work is a subproblem (a scenario or a proper bundle); section 1.
- When the user gives no files directory, the files go to a new directory
  under the working directory, removed at the end of the run (2026-12-17);
  section 10.7.
- Options any pass kind uses have the prefix `dispatch_`, and
  `--lagrangian-dispatch` turns on the Lagrangian spoke (2026-12-17);
  section 10.7.
- The timed gap rule in C++ is in phase II (2026-12-17); phase 1 uses the
  solver's time limit and MIP gap. Section 10.6.
- The box bound transfer, the early bound and mixed passes are in phase II
  (2026-12-17); phase 1 reports a bound only when a pass ends. The LP-dual
  form waits on section 4. Section 5.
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
- Who writes the MPS/JSON files (2026-12-17). A routine run while the
  command line is processed tells the hub whether it has anything to do:
  - The input is already MPS+JSON (`--mps-files-directory`): its location is
    passed to the C++ bound spoke and nothing is written.
  - The input is a Pyomo model (a model module, SMPS, pickled scenarios or
    bundles) and the C++ bound spoke is requested: the hub writes the files,
    one set per bundle when the run bundles (works since PR #979), into the
    `--write-scenario-lp-mps-files-dir` directory if the user gave one.
    Where they go when the user gave none is an implementation detail.

  Today `--write-scenario-lp-mps-files-dir` is a mode that writes the files
  and stops (`write_scenario_lp_mps_files_only`), and `_do_decomp` refuses
  it, so writing them during a run is new. The spoke reads no file until the
  hub has written them all (a barrier on the global communicator during
  setup).
- The hub writes the files after its presolve and before W and prox are
  attached (2026-12-18). `--presolve` (FBBT, and OBBT if asked for) runs in
  the `SPOpt` constructor (`mpisppy/spopt.py`), so the files carry the
  tightened bounds of all variables, not only the nonants, and nonant
  bounds already made the same across scenarios. The C++ bound spoke has no
  Pyomo models and cannot presolve, so this is how it gets the tightening;
  presolve need not run on the spoke's ranks. The bounds stay valid under
  every W (section 4), so writing the files once is enough. Writing after
  `PH_Prep` would be wrong: `write_scenario_files` writes the active
  objective, which then has the W and prox terms. FW-APH's hub already
  writes its files after its constructor (`mpisppy/opt/aphfw.py`), so its
  files carry the presolved bounds too.

  Nonant bounds tightened later in the run (e.g. by `ReducedCostsFixer`)
  reach the C++ as `lb` and `ub` at the start of every pass (section 10.2),
  with no new files. Bounds on other variables tightened after setup would
  not reach it; nothing in mpi-sppy tightens those during a run today.

  Files the user wrote with the write-and-stop mode
  (`write_scenario_lp_mps_files_only`) carry no presolve: that mode builds
  an `SPBase`, not an `SPOpt`. Files written by the hub during a run with
  `--presolve` do.
- The C++ bound spoke never builds full Pyomo models. It builds a skeleton
  per home subproblem from the JSON files, as the agnostic driver
  (`mpisppy/agnostic/agnostic.py`) does for AMPL, GAMS and gurobipy guests:
  the nonant `Var`s, a zero objective (for the sense, and for W and prox
  terms), the tree node list and the probability. So `W_from_flat_list`, the
  communicators and the hub's W layout work unchanged.
- A pod defaults to the ranks on one compute node, with an option to
  set its size (2026-12-17); section 3.3. One rank per pod gives plain
  work stealing, and all ranks in one pod gives plain self-scheduling.
- Homes stay fixed to the hub's layout, and steals do all the balancing
  (2026-12-17); section 3.3. Homes assigned from solve-time averages are
  revisited only if the simulation in section 9 shows steals fall short.
- Inside a pod the order is longest-expected-first, with no preference
  for held models (2026-12-17): estimates are never equal, so a tie-break
  never applies, and a one-standard-deviation preference lost on sslp
  (section 3.9). Section 3.3. Solve times are kept as an exponentially
  weighted moving average.
- Claims use one counter per pod with the pod's subproblems in a list,
  not a flag per subproblem (2026-12-17); section 3.3, which also records
  the flag alternative.

- A rank that steals a subproblem from another pod reads its file from
  the shared filesystem (2026-12-17); section 3.4. Sending it over MPI is
  added only if cluster runs show filesystem load; no buddy pods.

- All the statistics in section 3.8 are reported (2026-12-17).
- The C++ moves to `mpisppy/cpp/` in a pull request of its own, before any
  dispatcher code (2026-12-17); section 10.1. FW-APH has two users, so the
  old build command and install path go away with no pointer, and
  `doc/src/aphfw.rst` notes the change. Pull request #980.
- The dispatcher module is named `mpisppy_dispatch` (2026-12-18); section
  10.2. It is installed as a top-level module next to `aphfw_cpp`, so a
  short name such as `_dispatch` could clash with another package.
- One solver environment per held model and one per streaming slot
  (2026-12-17); section 10.5. Not one per worker, which would tie held
  models to workers and work against longest-first.
- A caller-supplied environment is for Gurobi only (2026-12-18); sections
  10.5 and 10.6, item 3. The CPLEX interface uses Concert, which does not
  expose `CPXENVptr`: the CPLEX environment lives in each `IloCplex`, and
  reusing it would mean reusing the `IloCplex` and swapping the model it
  extracts. Xpress initializes once per process and HiGHS has no
  environment. The reason to share, a license checkout per environment, is
  Gurobi's.

Open: none.

## 9. Things to measure before committing to details

- Warm-start behavior (3.7) on an instance whose solves go past the root
  node, and Xpress on uc (cluster). Gurobi and CPLEX done on sslp and uc;
  Xpress on sslp.
- Reading MPS files from node-local storage on the cluster (disk and
  `/dev/shm`), and the startup copy from the parallel filesystem with all
  nodes copying at once (section 3.4). The reads on one machine are done
  (3.7).
- Time to claim a subproblem (one `MPI_Fetch_and_op`) while the rank
  hosting the counter is solving, with MPICH with and without
  `MPICH_ASYNC_PROGRESS=1`, and with OpenMPI, across nodes (section 3.3,
  issue #869). Inside one node with OpenMPI: no stall (section 3.9).
- How much steals shorten a pass compared with static ownership: simulated,
  section 3.9. Still to do: the same with solve times from a larger instance
  with more scenarios, since the spread in the runs of section 3.9 came from
  10 and 5 scenarios.
- For phase II: quality of the box transfer (section 5) along a real PH
  run, transferred bound versus a fresh solve, iteration by iteration.

## 10. Software design

Draft, 2026-12-17. The interfaces and data layouts that an implementation
plan needs; the plan is `outer_bound_dispatch_plan.md` in this directory. Each part proposes an answer; section 10.10 lists the parts that
need a decision from DLW.

### 10.1 Pieces and where they live

The dispatcher is not part of FW-APH, and a C++ inner bounder (an xhat
evaluation is a pass with the nonants fixed, section 3.5) will need the same
dispatch. So the C++ moves to a directory that names neither:

```
mpisppy/cpp/
  CMakeLists.txt, pyproject.toml, build.py   one build, one solver choice
  solver_interfaces/                          shared; now in aphfw_cpp
  aphfw/                                      FW-APH: today's FWAPH/, its
                                              bindings and tests
  dispatch/                                   the pass dispatcher (new)
```

- **The move** is its own pull request, before any dispatcher code: files
  move, nothing else changes. FW-APH keeps its `aphfw_` options and its
  module name. Its build command and the paths in CI, `run_coverage.bash`,
  the Codecov settings and `doc/src/aphfw.rst` change with the directory.
  The old build command (`python -m mpisppy.aphfw_cpp.build`) and install
  path (`pip install ./mpisppy/aphfw_cpp`) simply stop working; nothing
  points from them to the new ones. `doc/src/aphfw.rst` gives the new
  commands and says they changed, and when. The CI job `aphfw-highs` keeps
  its name, since job names are required checks.
- **FW-APH's own dispatch is not changed.** `groupController`,
  `spControllerBase` and the rest of `FWAPH/` keep their code, and FW-APH
  does not use the new dispatcher. Its only changes are the move above and
  the solver layer (section 10.6), where it keeps its current behavior.
- **C++ dispatcher**, new, in `mpisppy/cpp/dispatch/`, a second pybind11
  module (`mpisppy_dispatch`) of the same build.
- **Solver layer**, shared, with the changes of section 3.6 (section 10.6).
- **Python spoke**, new: `mpisppy/cylinders/dispatch_lagrangian_bounder.py`,
  class `DispatchLagrangianOuterBound(OuterBoundWSpoke)`.
- **Wiring**: a `cfg_vanilla` factory, `Config` options, `generic_cylinders`
  (writing the files, section 10.7) and `SPOKE_BUILD_ORDER` (section 10.7).

**Pass kinds.** The dispatcher knows nothing about Lagrangian bounds. Claims,
steals, windows, threads, the kill signal and the statistics are the same
for any pass; a *pass kind* supplies the rest:

| | Lagrangian bound (phase 1) | xhat evaluation (later) |
|---|---|---|
| what a pass sets on each subproblem | W, W on, nonant bounds | nonant bounds fixed to $\hat{x}$, W off |
| what a solve contributes | best bound | objective of the incumbent |
| a stopped MIP with no incumbent | its best bound counts | nothing: a failed solve |
| an infeasible subproblem | a failed solve | a result: $\hat{x}$ is infeasible |

A record (section 10.4) is kept for each pass kind, since a subproblem's
solve times and incumbents differ between them.

The dispatch logic calls the solver through one function object, "solve
subproblem *s* with these inputs and return the outcome". Tests (section
10.8) replace it with a stand-in that sleeps for a given time. That lets
the claims, steals and end of a pass be tested under `mpiexec` without a
solver.

### 10.2 Python and C++ interface

```
lib = mpisppy_dispatch.Dispatcher()
lib.init(comm,                # cylinder communicator (mpi4py), section 3.5
         files_dir,           # MPS + JSON directory
         node_local_dir,      # or None: read files_dir directly
         home_names,          # this rank's home subproblems, in hub order
         options)             # dict: K, M, pod size, solver options, ...
result = lib.run_pass(kind,       # pass kind, section 10.1
                      write_id,
                      W,          # list of arrays, one per home subproblem;
                                  #   None for a kind with W off
                      lb, ub)     # nonant bounds, same layout
# result: value (reduced over the cylinder), complete (bool),
#         killed (bool), number of failed solves
lib.set_kill_check(callable, seconds)
stats = lib.final_statistics()    # section 3.8, reduced over the cylinder
lib.finalize()
```

- `run_pass` releases the GIL and returns after the pass's `MPI_Iallreduce`
  completes, so every rank returns the same `result`.
- W and the bounds are passed in each subproblem's JSON nonant order. The
  Python skeleton (section 8) is built from the JSON files, so
  `W_from_flat_list` already fills it in that order. The C++ then matches by
  position, as for bundles (section 8).
- Probabilities come from the JSON files, which the skeleton also reads, so
  both sides agree.
- For an APH hub, the projection of W onto $\sum_s p_s W_s = 0$ (section
  2.2) stays in Python, before `run_pass`.
- `init` checks that MPI provides at least `MPI_THREAD_FUNNELED`.
  `mpisppy/MPI.py` asks mpi4py for `MPI_THREAD_MULTIPLE`; the check is for
  MPIs that give less.

Spoke `main`, in outline:

```
while not self.got_kill_signal():
    if self.update_Ws():                  # new write_id, coherent (2.2)
        self.receive_nonant_bounds()
        r = lib.run_pass(LAGRANGIAN, ...)
        if r.complete and not r.killed and r.failed == 0:
            self.send_bound(r.value)
```

### 10.3 Kill signal

`Spoke.got_kill_signal` reads the hub's shutdown word and then calls
`allreduce_or` on the cylinder communicator. That is a collective, so
Python cannot call it while the C++ is in a pass. Proposed:

- The dispatching thread, which is the Python main thread inside
  `run_pass`, calls back into Python every `seconds` (taking the GIL). The
  callback only reads the shutdown word, with no collective. Under
  `MPI_THREAD_FUNNELED` that is allowed, because the callback runs on the
  same thread.
- A rank that sees the word set raises the abort flag on its workers
  (`interruptSolve()`, section 3.5), stops claiming and stealing, and enters
  the end-of-pass reduction with a "killed" mark. The reduction carries the
  mark with the partial sum.
- The other ranks see the same word on their next check (the hub never
  clears it), so the pass ends within about one check period plus the time
  to interrupt a solve. Until then they may claim work that will be thrown
  away. Correctness does not depend on when each rank notices.
- A killed pass reports no bound. `main` then calls `got_kill_signal`, which
  agrees, and exits as it does now.

### 10.4 Windows and their layout

All windows are made with `MPI_Win_allocate` once in `init`, and each rank
holds `MPI_Win_lock_all` on them for the whole run. Every one-sided operation
is followed by `MPI_Win_flush` to its target.

**Startup table.** An `MPI_Allgather` gives every rank, for every
subproblem: home rank, pod, offsets into the home rank's windows,
nonant count, variable count. At 80,000 subproblems that is a few MB per
rank. A rank reads each home subproblem's MPS file once at startup to learn
its variable count.

**Claim window** (hosted by one rank per pod): a counter (int64) and the
pod's subproblems in claim order (int64 each), for the claims of section
3.3:

- A claim is `MPI_Fetch_and_op` (add 1) on the counter. A result *i* below
  the pod's count is a successful claim of entry *i* of the order,
  read with `MPI_Get` (or locally). Any other result is a failed claim. A
  thief does the same on another pod's counter.
- Failed claims push the counter past the end and do no harm.

**Pass-input window** (each rank, for its home subproblems): W, lower and
upper bounds, $3n_s$ doubles per subproblem. A thief reads them with
`MPI_Get`.

**Record window** (each rank, for its home subproblems), fixed size per
subproblem and pass kind:

| field | size |
|---|---|
| incumbents kept, valid count, write position | 2 int64 + `I` × variable count doubles |
| last value (bound or objective) and its `write_id` | 1 double, 1 int64 |
| moving average of solve time, solve count | 1 double, 1 int64 |

`I`, the number of incumbents kept, is an option (section 3.2: CPLEX gains
from several). For uc with `I` = 3 and 8 subproblems per rank, that is
8 × 3 × 438 KB, about 10.5 MB per rank for each pass kind.

**No locks.** During a pass only the claimer of a subproblem touches its
record (the claim is exclusive), and it writes and flushes before entering
the reduction. Records are read for the claim order only at the start of the
next pass, after the collective below.

**Pass start**, in this order on each rank:

1. Copy W and the bounds of its home subproblems into its pass-input
   window.
2. `MPI_Gather` on the pod communicator of the home subproblems' moving
   averages to the pod's host, which sorts them, writes the order list and
   resets the counter to zero.
3. `MPI_Barrier` on the cylinder communicator.

No claim or steal can start before every rank has finished steps 1 and 2.
That is the only collective a pass adds, apart from the final reduction.

### 10.5 Threads inside a rank

- One dispatching thread (the caller of `run_pass`) makes every MPI call:
  claims, steals, gets, puts, flushes, the reduction, and the polling of
  section 3.3 while it waits on its workers.
- K worker threads solve. Each one takes a job from the dispatching thread
  (subproblem, W, bounds, incumbents) and returns the outcome (bound,
  incumbent, termination, time). Workers never call MPI.
- Models: the M − K held models of section 3.2 and K streaming slots. A
  claimed subproblem that is not held is loaded into a free slot, from
  node-local storage or (if stolen) from `files_dir`.
- Gurobi environments (`GRBEnv`): one per held model and one per
  streaming slot, M on a rank, made once at startup. No two solves ever
  share an environment, so any worker can solve any held model and the
  longest-first order is never held up by an environment. A slot's
  environment is kept and reused for each model loaded into it. Under
  licenses that check out a license per environment (Gurobi token servers,
  for one) that is M checkouts per rank; the startup statistics report the
  number of environments made, and the time to make them.
- CPLEX, Xpress and HiGHS: each loaded model makes its own environment, as
  FW-APH's do (decided 2026-12-18, section 8). For CPLEX that is one
  `IloCplex` per model a slot loads. The startup and per-pass statistics
  show what that costs; if cluster runs show it matters, reusing a slot's
  `IloCplex` is a phase II item.
- When `MPISPPY_MPI_PROGRESS_THREAD=1` (PR #959), that helper thread also
  calls MPI. It needs `MPI_THREAD_MULTIPLE` anyway, so it does not weaken the
  FUNNELED argument for the dispatcher.

### 10.6 Solves that give no usable result

A solve's result is accepted by its **termination condition**, never by
the value the solver returns, since solvers differ on what they report after
a bad solve. The rules are the pass kind's (section 10.1); for the Lagrangian
bound:

| termination | bound used |
|---|---|
| optimal within gap | best bound |
| stopped: time limit, node limit, timed gap rule (phase II) | best bound if the solver reports one, with or without an incumbent (section 3.6, item 1) |
| interrupted by the kill signal | none; the pass is killed (section 10.3) |
| infeasible, unbounded, numerical error, solver error | none: a failed solve |

A failed solve is counted (section 3.8) and reported by name. The pass still
runs to its end, so the other ranks are not left waiting, but it sends no
bound. The run continues, and the next pass tries the subproblem again.
A Lagrangian subproblem that is truly infeasible makes the whole problem
infeasible. Phase 1 does not try to prove that; it reports it as a failure.
For an xhat evaluation an infeasible subproblem is an answer, not a
failure, and a pass could stop at the first one; that is for the xhat pass
kind to decide.

Maximization is refused in phase 1. The JSON files do not give the objective
sense, so the Python looks for it in the MPS file when it builds the
skeleton, and the C++ checks the sense its solver read. Either one stops the
run with a message.

The solver-layer changes of section 3.6, all in
`solver_interfaces/`, each covered by the existing FW-APH tests. Items 2
and 4 are phase II (decided 2026-12-17); phase 1 stops a solve only by the
solver's own time limit and MIP gap (`--lagrangian-iterk-mipgap`,
`--lagrangian-solver-options`, section 2.1), which end with their own
termination codes, so it does not need item 2.

1. accept a stopped MIP with no incumbent, returning its best bound and a
   termination code instead of throwing;
2. (phase II) tell an interrupt by the abort flag from a stop by the timed
   gap rule;
3. let the caller supply the Gurobi environment (`GRBEnv`), so a streaming
   slot reuses its environment (section 10.5; Gurobi only, section 8);
4. (phase II) a timed gap rule as a C++ solver callback;
5. a W-only objective update, and no `numeric_debug.lp` / `model.ilp`
   written to the working directory unless asked.

Each change is new behavior that the dispatcher asks for; FW-APH keeps what
it does today. A stopped MIP with no incumbent still throws unless the
caller asks for its bound (item 1). The timed gap stop is a new outcome that
FW-APH never sets up (items 2 and 4). A caller that supplies no environment
gets one per subproblem, as now (item 3). The full objective rebuild stays,
beside the W-only update, and the debug files are still written for FW-APH
unless it asks otherwise (item 5). The FW-APH tests then show nothing
changed for it.

FW-APH might gain from the timed gap rule too. When the pull request with
items 2 and 4 is opened, we post an issue proposing it for FW-APH, linked
from that pull request.

### 10.7 Options and wiring

- Two `Config` methods. `dispatch_args()` holds what any pass kind uses,
  all with the prefix `dispatch_` (so `--dispatch-pod-size` and so on): K,
  M, pod size, `I`, node-local directory, files directory, kill-check
  period, the per-pass and per-solve CSV files of section 3.8.
  `dispatch_lagrangian_args()` holds `--lagrangian-dispatch`, the flag that
  turns the spoke on. The spoke takes `--lagrangian-solver-name`,
  `--lagrangian-solver-options` and `--lagrangian-iterk-mipgap`. It has no
  solve at iteration 0, so options for iteration 0 do not apply, and
  `--lagrangian-starting-mipgap`, `--lagrangian-mipgaps-json` and
  `--lagrangian-try-jensens-first` are refused unless `--lagrangian` is also
  on. A later xhat spoke adds its own flag and shares the `dispatch_`
  options. (Decided 2026-12-17; FW-APH uses `aphfw_`.)
- Solver options go to the solver under its own names, and a name it does not
  know is an error. CPLEX is the exception: Concert has no lookup by name, so
  the CPLEX build takes only the relative MIP gap, the time limit and the
  number of threads, and ignores other options with a warning.
- Bundles and `--cvar` take two steps when the input is
  `--mps-files-directory`: write the files with `--scenarios-per-bundle` or
  `--cvar`, then run from them without that option (for bundles, with
  `--turn-off-names-check`). The spoke solves the files as they are, so it
  refuses both options in the run itself.
- The moving-average weight is a named constant in the C++, documented, not an
  option (section 3.2 left it to the implementation).
- `cfg_vanilla.dispatch_lagrangian_spoke(...)` builds the spoke dict.
- `generic_cylinders`: the routine of section 8 that decides whether the hub
  writes the files. If the input is Pyomo and the spoke is on, the hub
  writes them with `write_scenario_files`, then a barrier on the global
  communicator. It writes them after the hub's constructor (so after
  presolve) and before `PH_Prep` attaches W and prox (section 8). When the user gave no directory
  (`--write-scenario-lp-mps-files-dir`), files go to a new directory under
  the working directory, removed at the end of the run (decided
  2026-12-17). Global rank 0 makes it with a unique name (Python's
  `tempfile.mkdtemp` with `dir` the working directory), so two runs in one
  directory do not collide, and broadcasts the name. A run that dies
  leaves the directory behind. A directory the user gave is never
  removed.
- `SPOKE_BUILD_ORDER` and `SPOKE_FLAGS` (OOTB) gain the new flag, which
  `test_out_of_the_box.py` already requires. OOTB does not turn the spoke on
  by itself in phase 1.
- The `mpisppy_dispatch` module is built for one solver. The spoke checks at
  construction that it matches `--solver-name` (ignoring `_persistent`) and
  stops with a message if not.

### 10.8 Tests

- **C++, no solver** (`ctest`, under `mpiexec -np 4`): the stand-in solve
  of section 10.1 with given times. Checks that every subproblem is solved
  exactly once per pass, over many passes, with pod sizes 1, 2 and 4;
  that steals happen when one pod's work is longer; and that a kill
  mid-pass ends every rank's `run_pass` with `killed`.
- **C++ with HiGHS**: the solver-layer changes of section 10.6, on the
  existing small test problems.
- **Three-way bound check** (`mpiexec`): the EF, the Python Lagrangian
  (`LagrangianOuterBound`'s solve of one pass) and the C++ Lagrangian (one
  `run_pass`), on farmer with integers and on a small sslp, at two W:
  - W = 0: both Lagrangians give the wait-and-see bound;
  - a fixed nonzero W, computed by the test driver from a formula in the
    scenario and nonant numbers and projected to have mean zero at every
    tree node, so the test needs no W file.

  At each W the two Lagrangian bounds agree to within the MIP gap, and
  both are at most the EF optimum. A test
  driver sets W on both and runs one pass of each, not a live run with a
  hub, since in a live run each spoke bounds whichever hub W is current
  when its pass starts, and the two could bound different W. Cases: M ≥
  homes, M < homes (reloads), pod size 1 (steals), bundles. No test
  compares the EF and the two Lagrangians today:
  `test_multistage_finds_the_ef_optimum` (`test_aphfw_hub.py`) checks the
  Python Lagrangian against the EF only, and FW-APH's C++ Lagrangian bounds
  are not compared with either.
- **Python, end to end** (`mpiexec`, a hub plus the spoke): farmer with
  integers, with `--lagrangian-dispatch` and `--xhatshuffle`, closes the
  gap to the EF optimum.
- CI: in the `aphfw-highs` job (the only one with a solver C API). The new
  test files go in their own file, registered in the workflow and in
  `run_coverage.bash`; no skipped tests.
- Gurobi, CPLEX and Xpress locally; runs across nodes, and the
  measurements of section 9, on the cluster.

### 10.9 Checkpointing

Phase 1 does not save records. A resumed run starts the spoke with no
estimates, as a first pass (section 3.9 gives its cost). The new options go
in `NON_STRUCTURAL_CFG_KEYS`, so a resume may add or drop the spoke, as it
may for the certified outer bound (PR #838).

### 10.10 Questions for DLW

None at present.
