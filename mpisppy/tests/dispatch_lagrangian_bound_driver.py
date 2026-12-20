###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Driver for test_dispatch_lagrangian.py: the Python and the C++ Lagrangian
bounds of the scenarios in a directory of MPS and nonant files, at the same W.

    mpiexec -np N python -m mpi4py dispatch_lagrangian_bound_driver.py \
        files_dir W_scale solver_name [upper_bound]

Each W is a fixed function of the scenario and the nonant, made to have
probability-weighted mean zero, times W_scale.  If upper_bound is given, it is
put on the first nonant of every scenario, as if the hub had sent it.  Prints one JSON line: the Python
bound, and for each set of dispatcher options the bounds of two passes and the
final statistics' sums.
"""
import json
import math
import os
import sys
from types import SimpleNamespace

import mpisppy.phbase as phbase
from mpisppy import MPI
from mpisppy.cylinders.dispatch_lagrangian_bounder import (
    _DispatchLagrangianMixin,
    format_statistics,
    skeleton_creator,
)
from mpisppy.cylinders.lagrangian_bounder import _LagrangianMixin
from mpisppy.cylinders.spcommunicator import SPCommunicator
from mpisppy.cylinders.spwindow import Field
from mpisppy.problem_io import mps_module

GAP = 1e-6

CASES = {
    "all in memory": {},
    "one model in memory": {"models_in_memory": 1},
    "two threads": {"simultaneous_solves": 2, "models_in_memory": 2},
    "pods of one": {"pod_size": 1},
    "no starts": {"incumbents_kept": 0},
    "node-local copies": {"node_local_dir": None},  # filled in below
}


def make_opt(creator, kwargs, names, solver_name, **options):
    return phbase.PHBase(
        dict({"solver_name": solver_name, "PHIterLimit": 1, "defaultPHrho": 1.0,
              "convthresh": 0.0, "verbose": False, "display_progress": False,
              "display_timing": False,
              # a bundle's file names the nonants after its first scenario
              "turn_off_names_check": names[0].startswith("Bundle"),
              "iter0_solver_options": {"mipgap": GAP, "threads": 1},
              "iterk_solver_options": {"mipgap": GAP, "threads": 1}}, **options),
        names, creator, scenario_creator_kwargs=kwargs)


def set_W(opt, scale):
    """Mean zero over the scenarios.  All of them are two-stage."""
    n = len(opt.all_scenario_names)
    probs = opt.mpicomm.allgather(
        {name: s._mpisppy_probability for name, s in opt.local_scenarios.items()})
    prob = {name: p for part in probs for name, p in part.items()}

    def raw(k, i):
        return math.sin(1.0 + 3.7 * k + 1.3 * i)

    order = {name: k for k, name in enumerate(opt.all_scenario_names)}
    for name, s in opt.local_scenarios.items():
        for i, ndn_i in enumerate(s._mpisppy_data.nonant_indices):
            mean = sum(prob[other] * raw(k, i) for other, k in order.items())
            s._mpisppy_model.W[ndn_i]._value = scale * (raw(order[name], i) - mean)
    assert n > 1


def tighten(opt, upper_bound):
    """SPCommunicator.receive_nonant_bounds, with a hub that has sent
    upper_bound for the first nonant."""
    received = {}

    def get_receive_buffer(buf, field, idx):
        return True

    def spoke_buffers(field, first, rest):
        n = len(next(iter(opt.local_scenarios.values()))._mpisppy_data.nonant_indices)
        received[field] = [(0, None, [first] + [rest] * (n - 1))]

    inf = float("inf")
    spoke_buffers(Field.NONANT_LOWER_BOUNDS, -inf, -inf)
    spoke_buffers(Field.NONANT_UPPER_BOUNDS, upper_bound, inf)
    SPCommunicator.receive_nonant_bounds(SimpleNamespace(
        opt=opt, cylinder_rank=1, receive_field_spcomms=received,
        get_receive_buffer=get_receive_buffer))


def main(files_dir, scale, solver_name, upper_bound=None):
    names = mps_module.scenario_names_creator(None)
    n = len(names)

    class PythonLagrangian(_LagrangianMixin):
        def __init__(self, opt):
            self.opt = opt

        def receive_nonant_bounds(self):
            pass  # there is no hub

    class CppLagrangian(_DispatchLagrangianMixin):
        def __init__(self, opt):
            self.opt = opt

    python = PythonLagrangian(make_opt(
        mps_module.scenario_creator,
        {"cfg": SimpleNamespace(mps_files_directory=files_dir)}, names, solver_name))
    python.lagrangian_prep()
    python.opt._PHIter = 1
    set_W(python.opt, scale)
    if upper_bound is not None:
        tighten(python.opt, upper_bound)
    out = {"python": python.lagrangian(), "cases": {}, "scenarios": n}

    for case, options in CASES.items():
        options = dict(options)
        if "node_local_dir" in options:
            options["node_local_dir"] = os.path.dirname(files_dir)
        cpp = CppLagrangian(make_opt(
            skeleton_creator, {"files_dir": files_dir}, names, solver_name,
            dispatch_options=dict(
                {"files_dir": files_dir, "kill_check_seconds": 1.0}, **options)))
        cpp.lagrangian_prep()
        set_W(cpp.opt, scale)
        if upper_bound is not None:
            tighten(cpp.opt, upper_bound)
        bounds = [cpp.lagrangian(1), cpp.lagrangian(2)]
        stats = cpp.finish_dispatch()
        format_statistics(stats, 0)
        out["cases"][case] = {"bounds": bounds,
                              "stats": {k: v["sum"] for k, v in stats.items()}}
    if MPI.COMM_WORLD.Get_rank() == 0:
        print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    mps_module.mps_files_directory = sys.argv[1]
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3],
         float(sys.argv[4]) if len(sys.argv) > 4 else None)
