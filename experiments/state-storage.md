# State storage experiments (AAMAS 2027)

These are Tyr's experiments of the paper on state compression with tree databases. They compare the storage of
the states with the same searches on the same tasks:

| Build | Storage | CMake options |
|---|---|---|
| `joint` | the baseline: a hash table with a state's fluent facts and derived atoms in one row | `-DTYR_LIFTED_STATE_ENCODING=Sparse -DTYR_STATE_STRUCTURAL_SHARING=OFF -DTYR_STATE_JOINT_ROWS=ON` |
| `tree-2` | trees with two children per node, as in the paper | `-DTYR_LIFTED_STATE_ENCODING=Sparse -DTYR_STATE_TREE_ARITY=2` |
| `tree-4` | trees with four children per node | `-DTYR_LIFTED_STATE_ENCODING=Sparse -DTYR_STATE_TREE_ARITY=4` |
| `tree-2-dense`, `tree-4-dense` | the same trees over dense lifted states (one bit per atom) | as above, with `-DTYR_LIFTED_STATE_ENCODING=Dense` |

## Build

This needs GCC 14 or another C++20 compiler and Python 3.11 or newer.

```console
python3 -m venv .venv
.venv/bin/pip install 'cmake>=3.21' 'lab>=8.10' 'pyyggdrasil>=0.20.0,<0.21' 'pyurd>=0.11.0,<0.12' \
  'pyvefr>=0.10.0,<0.11' 'pypddl>=1.21.0,<1.22' 'pypddl-datasets>=0.0.24,<0.1'

build() {
  .venv/bin/cmake -S . -B "build/$1" -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
    -DCMAKE_PREFIX_PATH="$(.venv/bin/python -c 'import pypddl, pyyggdrasil; print(f"{pypddl.native_prefix()};{pyyggdrasil.native_prefix()}")')" \
    -DTYR_BUILD_EXECUTABLES=ON "${@:2}" &&
  .venv/bin/cmake --build "build/$1" --target astar_eager gbfs_lazy -j16
}
build joint -DTYR_LIFTED_STATE_ENCODING=Sparse -DTYR_STATE_STRUCTURAL_SHARING=OFF -DTYR_STATE_JOINT_ROWS=ON
for arity in 2 4; do
  build "tree-$arity" -DTYR_LIFTED_STATE_ENCODING=Sparse -DTYR_STATE_TREE_ARITY=$arity
  build "tree-$arity-dense" -DTYR_LIFTED_STATE_ENCODING=Dense -DTYR_STATE_TREE_ARITY=$arity
done
```

The builds of the paper also used profile-guided optimization (`TYR_PGO`), which changes the time but not the search.

## Run

`run_search.py` ([README](README.md)) runs one build and planner at a time. The plan validator `Validate` must be on
`PATH`. A short local trial of A* with blind search:

```console
for storage in joint tree-2; do
  .venv/bin/python experiments/run_search.py --build-dir "build/$storage" \
    --what experiments/configs/what/astar_eager/state-storage.json \
    --how experiments/configs/how/local-build-2500m-1s.json \
    --output-dir "experiments/data/state-storage/$storage-astar_eager" --all
done
```

The experiments of the paper take 30 minutes and 4000 MiB per run. On Arrhenius, with your own account:

```console
for storage in joint tree-2 tree-4; do
  for planner in astar_eager gbfs_lazy; do
    .venv/bin/python experiments/run_search.py --build-dir "build/$storage" --account <account> \
      --what "experiments/configs/what/$planner/state-storage.json" \
      --how experiments/configs/how/arrhenius-build-4000m-1800s-1cpu.json \
      --output-dir "experiments/data/state-storage/$storage-$planner" --all
  done
done
```

This runs the classical suites. The numeric tasks are the suites `ipc2023-numeric` and `mine-pddl-numeric`, which the
paper runs without FF: add `--suite ipc2023-numeric --suite mine-pddl-numeric`, for lazy GBFS also
`--configuration gbfs-lazy-goalcount`, and another output directory. Each `<output directory>-eval` then holds the
report and the `properties` file with all values.

The grounded runs use the builds `joint` and `tree-2` on the classical suites, with the planner option `-G`. For
`run_search.py`, set `task_kind` to `ground` in a copy of the configuration files. The scripts
`state_storage_<suite>_ground_{ff,gc_blind}_2026_12_31_pgo.py` are the ones that produced the published grounded results.
They expect the builds in `build/v024`, so they document those runs rather than being a starting point for new ones.

## Versions behind the published results

The published lifted runs come from earlier commits of this branch. On a sample of 160 tasks and searches from all suites,
version 0.22.0 expanded and stored the same states with the same state memory as all three published storages.

| Results | Commit | Tyr |
|---|---|---|
| joint baseline and trees with arity 4 | `c499a7a9` | 0.20.0 |
| trees with arity 2, sparse and dense | `3f880b155` | 0.21.0 |
| grounded | `86f2e54a0` | 0.24.0 |
