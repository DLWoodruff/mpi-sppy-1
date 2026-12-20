###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Tests for the Lagrangian spoke that solves in C++ (--lagrangian-dispatch).

They need the compiled module mpisppy_dispatch, built by
python -m mpisppy.cpp.build, and mpiexec; without them they fail rather than
skip, except the tests in TestWithoutTheModule, which need neither.

The Pyomo solver is $MPISPPY_APHFW_TEST_SOLVER, else gurobi.  It must be the
solver that mpisppy_dispatch was built for.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mpisppy.cylinders.dispatch_lagrangian_bounder as bounder
import mpisppy.utils.cfg_vanilla as vanilla
import mpisppy.utils.config as config
from mpisppy.generic.parsing import add_driver_args
from mpisppy.tests.utils import REPO_ROOT, aphfw_test_solver, subprocess_env
from mpisppy.utils import sputils

SOLVER = aphfw_test_solver()
DRIVER = os.path.join(REPO_ROOT, "mpisppy", "tests",
                      "dispatch_lagrangian_bound_driver.py")
FARMER = (os.path.join(REPO_ROOT, "examples", "farmer"),
          ["--module-name", "farmer", "--farmer-with-integers"])
SSLP = (os.path.join(REPO_ROOT, "examples", "sslp"),
        ["--module-name", "sslp", "--instance-name", "sslp_5_25_50",
         "--sslp-data-path", "./data"])


def run(argv, cwd, np=None):
    """Run a Python module or script; return its output."""
    start = [sys.executable, "-m", "mpi4py"]
    if np is not None:
        start = ["mpiexec", "-np", str(np)] + start
    done = subprocess.run(start + argv, cwd=cwd, env=subprocess_env(), text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=600)
    if done.returncode != 0:
        raise AssertionError(f"{argv} returned {done.returncode}:\n{done.stdout}")
    return done.stdout


def cylinders(argv, cwd, np=None):
    return run(["-m", "mpisppy.generic_cylinders"] + argv, cwd, np)


class FilesTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dispatch_test_")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.files = os.path.join(self.tmp, "files")

    def write_files(self, model, extra=()):
        where, args = model
        cylinders(args + list(extra) + [
            "--default-rho", "1", "--write-scenario-lp-mps-files-dir", self.files], where)

    def ef_optimum(self, model, extra=()):
        where, args = model
        # not --EF-mipgap, which does not reach HiGHS
        gap = sputils.translate_solver_options({"mipgap": 1e-6}, SOLVER)
        out = cylinders(args + list(extra) + [
            "--EF", "--EF-solver-name", SOLVER, "--EF-solver-options",
            " ".join(f"{name}={value}" for name, value in gap.items())], where)
        return float(re.search(r"EF objective: (\S+)", out).group(1))


class TestBounds(FilesTestCase):
    """The EF, the Python Lagrangian and the C++ Lagrangian."""

    def compare(self, W_scale, ef, upper_bound=None):
        bound_arg = [] if upper_bound is None else [str(upper_bound)]
        out = run([DRIVER, self.files, str(W_scale), SOLVER] + bound_arg, self.tmp, np=4)
        result = json.loads(re.search(r"^RESULT (.*)$", out, re.M).group(1))
        python = result["python"]
        tol = 1e-5 * abs(python)
        self.assertLessEqual(python, ef + tol)
        for case, found in result["cases"].items():
            for bound in found["bounds"]:
                with self.subTest(case=case, W_scale=W_scale):
                    self.assertIsNotNone(bound)
                    self.assertAlmostEqual(bound, python, delta=tol)
                    self.assertLessEqual(bound, ef + tol)
            stats = found["stats"]
            with self.subTest(case=case, W_scale=W_scale):
                self.assertEqual(stats["finished"], 2 * result["scenarios"])
                self.assertEqual(stats["failed"], 0)
        cases = result["cases"]
        # the cases did what they are named for
        self.assertGreater(cases["one model in memory"]["stats"]["solves_loaded"], 0)
        self.assertGreater(cases["node-local copies"]["stats"]["copy_bytes"], 0)
        self.assertGreater(cases["pods of one"]["stats"]["steal_attempts"], 0)
        self.assertEqual(os.listdir(self.tmp), ["files"])  # no copies left behind
        return python

    def test_farmer(self):
        self.write_files(FARMER, ["--num-scens", "9"])
        ef = self.ef_optimum(FARMER, ["--num-scens", "9"])
        at_zero = self.compare(0.0, ef)
        self.assertNotAlmostEqual(at_zero, self.compare(30.0, ef), delta=1.0)
        # A bound that cuts off the optimum, so the EF no longer says anything.
        tighter = self.compare(0.0, float("inf"), upper_bound=10.0)
        self.assertGreater(tighter, at_zero + 1.0)

    def test_farmer_bundles(self):
        # bundle files written beforehand are read as if they were scenarios
        self.write_files(FARMER, ["--num-scens", "12", "--scenarios-per-bundle", "2"])
        ef = self.ef_optimum(FARMER, ["--num-scens", "12"])
        for scale in (0.0, 30.0):
            self.compare(scale, ef)

    def test_sslp(self):
        self.write_files(SSLP)
        ef = self.ef_optimum(SSLP)
        for scale in (0.0, 5.0):
            self.compare(scale, ef)


class TestRun(FilesTestCase):
    """generic_cylinders with the spoke."""

    def run_farmer(self, extra=(), np=6):
        out = cylinders(
            ["--mps-files-directory", self.files, "--solver-name", SOLVER,
             "--default-rho", "1", "--max-solver-threads", "1",
             "--linearize-proximal-terms",  # HiGHS has no MIQP
             "--lagrangian-dispatch", "--xhatshuffle"] + list(extra), self.tmp, np)
        last = out.split("Statistics at termination")[-1].splitlines()[2].split()
        return out, float(last[-4]), float(last[-3])

    def test_farmer_closes_the_gap(self):
        self.write_files(FARMER, ["--num-scens", "6"])
        ef = self.ef_optimum(FARMER, ["--num-scens", "6"])
        out, bound, incumbent = self.run_farmer(
            ["--max-iterations", "300", "--rel-gap", "0.002"])
        self.assertAlmostEqual(incumbent, ef, delta=0.002 * abs(ef))
        self.assertLessEqual(bound, ef + 1e-5 * abs(ef))
        self.assertGreaterEqual(bound, ef - 0.003 * abs(ef))
        self.assertIn("--lagrangian-dispatch statistics:", out)
        self.assertIn(" 0 failed", out)

    def test_bundle_files(self):
        self.write_files(FARMER, ["--num-scens", "12", "--scenarios-per-bundle", "2"])
        ef = self.ef_optimum(FARMER, ["--num-scens", "12"])
        _, bound, incumbent = self.run_farmer(
            ["--max-iterations", "50", "--rel-gap", "0.002", "--turn-off-names-check"])
        self.assertLessEqual(bound, ef + 1e-5 * abs(ef))
        self.assertGreaterEqual(bound, ef - 0.01 * abs(ef))
        self.assertGreaterEqual(incumbent, ef - 1e-5 * abs(ef))

    def test_solves_stopped_at_once(self):
        # Solvers differ on whether such a solve has a bound.  If it has, the
        # bound must be valid; if not, the run goes on without one.
        self.write_files(FARMER, ["--num-scens", "6"])
        ef = self.ef_optimum(FARMER, ["--num-scens", "6"])
        _, bound, _ = self.run_farmer(
            ["--max-iterations", "3", "--lagrangian-solver-options", "time_limit=0"])
        self.assertLessEqual(bound, ef + 1e-5 * abs(ef))

    def test_unknown_solver_option_is_an_error(self):
        self.write_files(FARMER, ["--num-scens", "3"])
        with self.assertRaisesRegex(AssertionError, "no_such_option"):
            self.run_farmer(["--max-iterations", "3",
                             "--lagrangian-solver-options", "no_such_option=1"], np=3)


class TestWithoutTheModule(unittest.TestCase):
    """What is checked before the C++ is needed."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dispatch_test_")
        self.addCleanup(shutil.rmtree, self.tmp)

    def write(self, name, mps="NAME x\nROWS\n"):
        with open(os.path.join(self.tmp, name + ".mps"), "w") as f:
            f.write(mps)
        tree = {"scenarioData": {"scenProb": 0.5},
                "treeData": {"globalNodeCount": 2, "nodes": {
                    "ROOT": {"serialNumber": 0, "condProb": 1.0,
                             "nonAnts": ["x(1)", "x(2)"]},
                    "ROOT_0": {"serialNumber": 1, "condProb": 0.5,
                               "nonAnts": ["y"]}}}}
        with open(os.path.join(self.tmp, name + "_nonants.json"), "w") as f:
            json.dump(tree, f)

    def spoke(self, **values):
        cfg = config.Config()
        add_driver_args(cfg)
        cfg.add_to_config("mps_files_directory", "", str, None)
        for name, value in dict({"lagrangian_dispatch": True, "solver_name": "gurobi",
                                 "mps_files_directory": self.tmp,
                                 "default_rho": 1.0}, **values).items():
            cfg[name] = value
        module = SimpleNamespace(solver_name="gurobi")
        with patch.dict(sys.modules, {"mpisppy_dispatch": module}):
            return vanilla.dispatch_lagrangian_spoke(cfg, None, None, ["s0", "s1"])

    def test_skeleton(self):
        self.write("s0")
        model = bounder.skeleton_creator("s0", files_dir=self.tmp)
        self.assertEqual(model._mpisppy_probability, 0.5)
        self.assertEqual([n.name for n in model._mpisppy_node_list], ["ROOT", "ROOT_0"])
        self.assertEqual([[v.index() for v in n.nonant_vardata_list]
                          for n in model._mpisppy_node_list], [["x(1)", "x(2)"], ["y"]])

    def test_maximization_is_refused(self):
        for text in ("NAME x\nOBJSENSE\n    MAX\nROWS\n", "NAME x\nOBJSENSE MAXIMIZE\nROWS\n"):
            with self.subTest(text=text):
                self.write("s0", mps=text)
                with self.assertRaisesRegex(RuntimeError, "only minimization"):
                    bounder.skeleton_creator("s0", files_dir=self.tmp)
        self.write("s0", mps="* MAX\nNAME MAX\nOBJSENSE\n    MIN\nROWS\n N MAX\n")
        bounder.skeleton_creator("s0", files_dir=self.tmp)

    def test_spoke_dict(self):
        self.write("s0")
        self.write("s1")
        spoke = self.spoke(dispatch_pod_size=3)
        self.assertIs(spoke["spoke_class"], bounder.DispatchLagrangianOuterBound)
        options = spoke["opt_kwargs"]["options"]
        self.assertEqual(options["dispatch_options"]["pod_size"], 3)
        self.assertFalse(options["presolve"])

    def test_missing_files(self):
        self.write("s0")
        with self.assertRaisesRegex(RuntimeError, r"s1\.mps"):
            self.spoke()

    def test_options_it_cannot_take(self):
        self.write("s0")
        self.write("s1")
        for values, text in (
                ({"mps_files_directory": None}, "--mps-files-directory"),
                ({"scenarios_per_bundle": 2}, "--scenarios-per-bundle"),
                ({"lagrangian_starting_mipgap": 0.1}, "--lagrangian-starting-mipgap"),
                ({"solver_name": "cplex"}, "built for gurobi")):
            with self.subTest(values=values):
                with self.assertRaisesRegex(RuntimeError, text):
                    self.spoke(**values)
        self.spoke(solver_name="cplex", lagrangian_solver_name="gurobi_persistent")

    def test_missing_module(self):
        with patch.dict(sys.modules, {"mpisppy_dispatch": None}):
            with self.assertRaisesRegex(RuntimeError, "mpisppy_dispatch"):
                bounder.import_mpisppy_dispatch("gurobi")


if __name__ == "__main__":
    unittest.main()
