#!/usr/bin/env python
# Copyright (C) 2026 Dominik Drexler
# SPDX-License-Identifier: AGPL-3.0-only

"""Ground goal count and blind search with tyr 0.24.0 on the 1847 IPC optimal-track STRIPS tasks, to compare with Fast Downward.

Repeats these runs of state_storage_ipc_optimal_strips_ground_relevance_2026_12_27_pgo, some of which ran on a slow node, so that all
ground results come from one version. Same tasks, seed and limits
(30 minutes with grounding, 4000 MiB). The joint hash set and the tree with arity 2, both over bit-packed states, run
directly after each other on the same node. The builds `build/v024/USE-new-*` and their libraries in `build/v024/venv-new`
must stay untouched until all runs are done. They are tyr 0.24.0 with JointHashset (commit 86f2e54a0) with profile-guided
optimization, trained on the tasks and searches of tools/train_pgo.py. A short fixed planner run before and after each run
(`probe_before_ms`, `probe_after_ms`) shows slow nodes. The planner runs from the node's memory (`run_local.sh`).

Usage: `python experiments/state_storage_ipc_optimal_strips_ground_gc_blind_2026_12_31_pgo.py --all` submits to Arrhenius. With `SMOKE=1` it runs a few
tasks locally under tiny limits instead.
"""

import csv
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pypddl_datasets
from lab.environments import ArrheniusEnvironment, LocalEnvironment
from lab.experiment import Experiment
from lab.reports import Attribute, geometric_mean
from parser_search import SearchParser
from report import BaseReport

DIR = Path(__file__).resolve().parent
REPO = DIR.parent
SMOKE = os.environ.get("SMOKE") == "1"
NAME = Path(__file__).stem + ("-smoke" if SMOKE else "")
EXP_PATH = Path(os.environ["SMOKE_DIR"]) / NAME if SMOKE else DIR / "data" / NAME

ACCOUNT = "naiss2026-3-660-cpu"
MEMORY_LIMIT_MIB = 300 if SMOKE else 4000
WALL_TIME_LIMIT_S = 5 if SMOKE else 1800
SEED = 0
# Dataset suite -> prefix of its domain names that the paper's data omits.
SUITES = {
    "ipc-optimal-strips": "classical-downward-benchmarks-",
}
EXPECTED_TASKS, EXPECTED_DOMAINS = 1847, 66

# Prefix of the algorithm name -> build.
STORAGES = {
    "GROUND-JOINT-HASHSET": "joint",
    "GROUND-TREE-VECTOR-A2": "tree",
}
TREE_ARITY = {"GROUND-JOINT-HASHSET": None, "GROUND-TREE-VECTOR-A2": 2}
# These lack objects in the installed data-v0.0.7; the baseline's runs of them use data-v0.0.8, too.
REPAIRED_TASKS = {
    ("caldera-opt18-adl", "p01.pddl"),
    ("citycar-opt14-adl", "p2-2-2-1-2.pddl"),
    ("organic-synthesis-opt18-strips", "p03.pddl"),
}
# Configuration names as in the paper's data. The paper-era scripts passed -S and used preferred operators (default).
SEARCHES = {
    "astar-blind": ("astar_eager", ["-H", "blind", "-S"]),
    "gbfs-lazy-goalcount": ("gbfs_lazy", ["-H", "goal_count", "-S"]),
}
ALGORITHMS = [f"{storage}-{search}" for search in SEARCHES for storage in STORAGES]

MIB = 1024 * 1024


def paper_task(prefix: str, domain: str, problem: str) -> tuple[str, str]:
    """Return the domain and problem name that the paper's data uses."""
    if not domain.startswith(prefix):
        msg = f"unexpected domain: {domain}"
        raise ValueError(msg)
    return domain.removeprefix(prefix), problem


def data_path(path: Path, domain: str, problem: str) -> Path:
    """Return the path of a task's file in the data version that its run uses."""
    if (domain, problem) not in REPAIRED_TASKS:
        return path
    repaired = Path(str(path).replace("data-v0.0.7", "data-v0.0.8"))
    if repaired == path or not repaired.is_file():
        msg = f"no repaired file for {path}"
        raise FileNotFoundError(msg)
    return repaired


def add_paper_statistics(content: str, props: dict) -> None:
    """Add the paper's memory score (2 MiB scores 1, 4 GiB scores 0, unsolved scores 0) and per-state memory."""
    # The planner searched the whole state space without a plan: the task is unsolvable, which the paper counts as solved.
    if (
        "No plan file found." in content
        and "total_time_ns" in props
        and "length" not in props
        and not props["out_of_memory"]
        and not props["out_of_time"]
    ):
        props["unsolvable"] = props["coverage"] = 1
    memory = props.get("states_memory_usage_bytes")
    solved = props.get("coverage") and memory
    low, high = math.log(2 * MIB), math.log(4096 * MIB)
    props["memory_score"] = min(1.0, max(0.0, 1 - (math.log(memory) - low) / (high - low))) if solved else 0.0
    if memory is not None:
        props["states_memory_mib"] = memory / MIB
        if props.get("num_registered_states"):
            props["state_bytes_per_state"] = memory / props["num_registered_states"]
    if {"num_fluent_atoms", "num_derived_atoms", "num_fluent_fterms"} <= props.keys():
        props["num_state_variables"] = sum(
            props[name] for name in ("num_fluent_atoms", "num_derived_atoms", "num_fluent_fterms")
        )


def drop_infinite_values(run: dict) -> dict:
    """Hide infinite values (FF on some unsolvable tasks) from the HTML report because Lab cannot color them."""
    return {key: value for key, value in run.items() if not (isinstance(value, float) and math.isinf(value))}


def write_paper_tables() -> None:
    """Check the fetched runs and write the paper's table, pairwise comparisons, and one CSV row per run."""
    eval_dir = Path(f"{EXP_PATH}-eval")
    runs = list(json.loads((eval_dir / "properties").read_text()).values())
    by_key = {(run["algorithm"], run["domain"], run["problem"]): run for run in runs}
    tasks = sorted({(run["domain"], run["problem"]) for run in runs})
    lines = [f"runs: {len(runs)} (expected {len(ALGORITHMS) * len(tasks)}), tasks: {len(tasks)}"]

    lines.append(f"\n{'algorithm':34s} {'C':>5s} {'OOM':>5s} {'OOT':>5s} {'other':>5s} {'invalid':>7s} {'MS':>7s}")
    for algorithm in ALGORITHMS:
        own = [run for run in runs if run["algorithm"] == algorithm]
        total = Counter()
        for run in own:
            total["C"] += run["coverage"]
            total["invalid"] += run["invalid"]
            total["MS"] += run["memory_score"]
            if not run["coverage"]:
                total["OOM" if run["out_of_memory"] else "OOT" if run["out_of_time"] else "other"] += 1
        lines.append(
            f"{algorithm:34s} {total['C']:5d} {total['OOM']:5d} {total['OOT']:5d} {total['other']:5d} "
            f"{total['invalid']:7d} {total['MS']:7.1f}"
        )

    lines.append("\nPairwise (A vs B): domain wins, and over jointly solved tasks geometric means of B/A")
    for search in SEARCHES:
        coverage = defaultdict(Counter)
        for run in runs:
            coverage[run["algorithm"]][run["domain"]] += run["coverage"]
        names = [f"{storage}-{search}" for storage in STORAGES]
        for index, first in enumerate(names):
            for second in names[index + 1 :]:
                a, b = coverage[first], coverage[second]
                domains = {domain for domain, _ in tasks}
                wins = sum(a[d] > b[d] for d in domains), sum(b[d] > a[d] for d in domains)
                pairs = [(by_key.get((first, *task)), by_key.get((second, *task))) for task in tasks]
                pairs = [(x, y) for x, y in pairs if x and y and x["coverage"] and y["coverage"]]
                # All storages must search identically; total expansions and plans are deterministic.
                different = sum(
                    any(x.get(k) != y.get(k) for k in ("cost", "length", "num_expanded", "num_registered_states"))
                    for x, y in pairs
                )
                ratios = [
                    geometric_mean([y[k] / x[k] for x, y in pairs if x.get(k) and y.get(k)] or [math.nan])
                    for k in ("states_memory_usage_bytes", "search_time_s", "total_time_s")
                ]
                lines.append(
                    f"{first} vs {second}: wins {wins[0]}-{wins[1]}, joint {len(pairs)}, different searches "
                    f"{different}, memory {ratios[0]:.3f}, search time {ratios[1]:.3f}, total time {ratios[2]:.3f}"
                )
    text = "\n".join(lines) + "\n"
    (eval_dir / "paper-tables.txt").write_text(text)
    print(text)

    columns = """algorithm domain problem coverage out_of_memory out_of_time invalid unsolvable cost length
        num_expanded num_generated_successors num_registered_states search_time_s total_time_s states_memory_usage_bytes
        peak_memory_usage_bytes memory_score state_bytes_per_state num_objects num_fluent_atoms num_derived_atoms
        num_fluent_fterms num_state_variables packed_state_bytes planner_wall_clock_time_s planner_exit_code node""".split()
    with (eval_dir / "runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(runs, key=lambda run: (run["domain"], run["problem"], run["algorithm"])))


class BlockEnvironment(ArrheniusEnvironment):
    """Run all storages of a task and search one after another in the same array task, in random order.

    A slow node then slows down all storages alike. The runs of a block have consecutive IDs.
    """

    BLOCKS_PER_TASK = 12

    def _get_num_runs_per_task(self) -> int:
        return self.BLOCKS_PER_TASK * len(STORAGES)

    def _get_task_order(self, num_tasks: int) -> list[int]:
        size = len(STORAGES)
        if num_tasks % size:
            msg = f"{num_tasks} runs do not form blocks of {size}"
            raise ValueError(msg)
        blocks = [random.sample(range(first, first + size), size) for first in range(1, num_tasks + 1, size)]
        random.shuffle(blocks)
        return [run for block in blocks for run in block]


def make_experiment() -> Experiment:
    """Build the experiment with all runs and the parse, fetch, and report steps."""
    if SMOKE:
        environment = LocalEnvironment(processes=8)
    else:
        # One fat core has about 11.5 GiB, enough for the 4000 MiB of a run plus Lab's overhead.
        environment = BlockEnvironment(
            partition="fat",
            qos="normal",
            cpus_per_task=1,
            memory_per_cpu="5400M",
            time_limit_per_task="12:50:00",  # 24 runs of 30 minutes per array task
            extra_options=f"#SBATCH --account={ACCOUNT}",
        )
    experiment = Experiment(path=EXP_PATH, environment=environment)
    parser = SearchParser()
    parser.add_pattern("node", r"node: (\S+)", "driver.log", str)
    parser.add_pattern("planner_exit_code", r"planner exit code: (-?\d+)", "driver.log", int)
    parser.add_pattern("planner_wall_clock_time_s", r"planner wall-clock time: ([\d.]+)s", "driver.log", float)
    for when in ("before", "after"):
        parser.add_pattern(f"probe_{when}_ms", rf"\[Probe\] {when}: (\d+) ms", "run.log", int)
    parser.add_function(add_paper_statistics)
    experiment.add_parser(parser)
    experiment.add_resource("run_planner", DIR / "run_planner_filtered.sh")
    for storage, policy in STORAGES.items():
        # Each build has its own libraries, which run_local.sh reads from its own folder.
        for file in ("probe.sh", "probe-domain.pddl", "probe-problem.pddl", "run_local.sh", "libs.txt"):
            experiment.add_resource(
                f"{Path(file).stem}_{policy}".replace("-", "_"), REPO / "build/v024/run" / policy / file, f"{policy}/{file}"
            )
        for planner in ("astar_eager", "gbfs_lazy"):
            name = f"{planner}_{storage}".lower().replace("-", "_")
            experiment.add_resource(name, REPO / "build" / "v024" / f"USE-new-{policy}" / "exe" / planner, f"{name}")

    tasks = [
        (suite, paper_task(prefix, task.domain, task.problem), task)
        for suite, prefix in SUITES.items()
        for domain in pypddl_datasets.fetch_suite(suite).domains
        for task in domain.tasks
    ]
    names = {name for _, name, _ in tasks}
    if len(names) != EXPECTED_TASKS or len({domain for domain, _ in names}) != EXPECTED_DOMAINS:
        msg = f"unexpected benchmark set: {len(names)} tasks"
        raise ValueError(msg)
    if SMOKE:
        tasks = tasks[:: len(tasks) // 12]

    for suite, (domain, problem), task in tasks:
        for search, (planner, options) in SEARCHES.items():
            for storage, policy in STORAGES.items():
                algorithm = f"{storage}-{search}"
                executable = "{" + f"{planner}_{storage}".lower().replace("-", "_") + "}"
                astar = "{" + f"astar_eager_{storage}".lower().replace("-", "_") + "}"
                run = experiment.add_run()
                run.add_resource("domain", data_path(task.domain_path, domain, problem), symlink=True)
                run.add_resource("problem", data_path(task.task_path, domain, problem), symlink=True)
                run.add_command(
                    "probe-before", ["{probe_%s}" % policy, "before", astar, "{run_local_%s}" % policy], wall_time_limit=300, memory_limit=1000
                )
                run.add_command(
                    "planner",
                    ["{run_planner}", "{domain}", "{problem}", "plan.out", "{run_local_%s}" % policy, executable]
                    + ["-D", "{domain}", "-P", "{problem}", "-O", "plan.out", "-R", str(SEED), "-G", *options],
                    wall_time_limit=WALL_TIME_LIMIT_S,
                    memory_limit=MEMORY_LIMIT_MIB,
                )
                run.add_command(
                    "probe-after", ["{probe_%s}" % policy, "after", astar, "{run_local_%s}" % policy], wall_time_limit=300, memory_limit=1000
                )
                for key, value in {
                    "domain": domain,
                    "problem": problem,
                    "suite": suite,
                    "dataset_problem": task.problem,
                    "algorithm": algorithm,
                    "storage": storage,
                    "tree_arity": TREE_ARITY[storage],
                    "task_kind": "ground",
                    "goal_relevance": True,
                    "tyr_version": "0.24.0",
                    "time_limit": None,
                    "wall_time_limit": WALL_TIME_LIMIT_S,
                    "memory_limit": MEMORY_LIMIT_MIB,
                    "id": [algorithm, domain, problem],
                }.items():
                    run.set_property(key, value)

    experiment.add_step("build", experiment.build)
    experiment.add_step("start", experiment.start_runs)
    experiment.add_step("parse", experiment.parse)
    experiment.add_fetcher(name="fetch")
    attributes = [
        "run_dir",
        *SearchParser.get_attributes(),
        Attribute("memory_score", min_wins=False, digits=2),
        Attribute("states_memory_mib", function=geometric_mean, digits=2),
        Attribute("state_bytes_per_state", function=geometric_mean, digits=1),
        "num_state_variables",
        "tree_arity",
        "tyr_version",
        "probe_before_ms",
        "probe_after_ms",
        "planner_wall_clock_time_s",
        "planner_exit_code",
        "node",
    ]
    experiment.add_report(BaseReport(attributes=attributes, filter_algorithm=ALGORITHMS, filter=drop_infinite_values), name="report", outfile="report.html")
    experiment.add_step("paper-tables", write_paper_tables)
    return experiment


if __name__ == "__main__":
    make_experiment().run_steps()
