# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `b_env`: creates `.env` by asking for each key, and checks the configuration and that its datasets can be read (`--check`, `--yes`, `--set`, `--load-all`, `--force`).
- `make check-tools`, run before every build target: lists the tools that are missing (compilers, cmake, cmp, conan and its default profile, MPI).

### Fixed

- The reports no longer need the system locale `es_ES`: `b_list results` and the Excel report failed where it is not installed.
- `--version` works in a directory without `.env`, in every command.
- `make install` creates the destination folder.
- `.env.example` lacked `discretize_algo` and `smooth_strat`, which are required.

### Changed

- The message for a missing `.env` says where it was looked for and how to create it.

## [1.1.8] - 2026-11-28

### Changed

- **Move to `bayesnet/1.5.1` and `pyclassifiers/1.1.2`** (the same PyClassifiers built on it). BayesNet 1.5.1 limits its prediction threads to the CPUs the process may use (the affinity mask on Linux) instead of 95% of every CPU of the node. Models, their versions and their results are those of 1.1.7.
- **Times of the boosted ensembles on shared nodes are lower and no longer depend on the size of the node.** With 1.1.7 and earlier, a process given 8 CPUs on a 384 CPU node created hundreds of thousands of threads per fold: `times_train` of `XBAODE` was 3.2 to 5.7 times higher than with the limit at 8 CPUs, and that of `XBA2DE` 1.8 to 3.3 times; `XA1DE` and `XA2DE` were not affected. Times measured with earlier versions on large nodes are not comparable with these.
- `BAYESNET_MAX_THREADS` sets the limit explicitly. `b_grid` processes launched with `mpirun --bind-to none` see every CPU of the job, so either bind them (`--map-by slot:PE=<n> --bind-to hwthread`) or set the variable (`mpirun -x BAYESNET_MAX_THREADS ...`). See `docs/troubleshooting.md`.
- `TestPlatform` expects Platform 1.1.8 and BayesNet 1.5.1.

## [1.1.7] - 2026-11-28

### Added

- Self-sufficient build environment for the Python classifiers. `make env`
  (run first by `debug`, `release`, `buildd`, `buildr`, `install`, `test` and
  `init`) builds inside the repository whatever is missing: a uv-managed
  CPython 3.12 with headers (`build_deps/python`, uv itself pinned and
  checksummed in `build_deps/uv`), a `.venv` with the packages pinned in the
  new `requirements.txt` and Boost.Python / Boost.NumPy 1.92.0
  (`build_deps/boost`). Nothing is installed in the system and no conda
  environment is needed.
- `scripts/bootstrap_python.py` and `scripts/bootstrap_boost.py`, shared
  verbatim with PyClassifiers.
  When `CXX` is set (a conda or module toolchain), Boost is built with that
  compiler instead of the first `gcc`/`clang` on `PATH`.
- The build is not disturbed by an active conda environment (as on the
  clusters, where the compiler comes from one): `scripts/python_conf.py` pins
  `Python3_LIBRARY` and `Python3_INCLUDE_DIR` in the Conan toolchain, so CMake
  does not link the environment's `libpython` found through
  `CMAKE_PREFIX_PATH`, and on Linux the Boost and Python library directories
  go ahead of any `-rpath` coming from `LDFLAGS`.
- `buildd` and `buildr` configure the build folder if it does not exist yet.

### Changed

- Python and Boost are pinned (CPython 3.12, Boost 1.92.0) instead of detected
  from the `PATH`, conda or the system, so every machine builds and runs with
  the same versions. `PYCLASSIFIERS_PYTHON` together with `BOOST_ROOT` still
  select an existing pair.
- The executables carry the library path of that Boost.Python and libpython
  and use by default the interpreter they were configured with: once copied to
  `~/bin` they run without `PYCLASSIFIERS_PYTHON`, `LD_LIBRARY_PATH` or
  `DYLD_LIBRARY_PATH`. `PYCLASSIFIERS_PYTHON` still overrides the interpreter.

## [1.1.6] - 2026-11-27

### Changed

- **Move to `pyclassifiers/1.1.1`**, which is built on `bayesnet/1.5.0`: the graph has a single BayesNet again and `conanfile.py` no longer forces it over the one `pyclassifiers` was built with.
- **Python and Boost are found through PyClassifiers.** `CMakeLists.txt` no longer looks for Boost.Python and Python itself: `find_package(PyClassifiers CONFIG REQUIRED)` discovers them and attaches them to `pyclassifiers::pyclassifiers`. PyClassifiers 1.1 is built for one CPython minor version and one exact Boost version, and Platform must be built with the same pair. The `Makefile` detects both (`python3` in the `PATH`, or `PYCLASSIFIERS_PYTHON`; the Boost of `BOOST_ROOT`, of the active conda environment or of the system, or `BOOST_VERSION`), prints them and passes them to Conan as the `python_abi` and `boost_version` options of `pyclassifiers`. Boost must provide its CMake config files and the versioned components (`python312`, `numpy312`).

### Fixed

- **Python classifiers are fitted without smoothing.** `b_main`, `b_grid experiment` and `b_grid search` passed the smoothing of `.env` (`smooth_strat`) to every classifier. PyClassifiers 1.0 ignored it; 1.1 throws for any value but `NONE`. `Models::smoothing` now returns `NONE` for the classifiers that derive from `pywrap::PyClassifier` and the requested value for the rest, so results of the BayesNet models do not change.
- **`SVC` and `XGBoost` store 0 nodes, edges and states**, as before: PyClassifiers 1.1 throws `std::logic_error` for the size measures of the classifiers that are not trees, and `run_fold` now takes that as 0 for Python classifiers only.

### Known

- `SVC` needs `--hyperparameters '{"probability": true}'`: since 1.1.4 the test score comes from `predict_proba`, which scikit-learn's `SVC` only has with that option. Without it the run stops with the Python error.

## [1.1.5] - 2026-11-27

### Changed

- Move to `bayesnet/1.5.0`, which adds the `adaboost` (`M1` | `SAMME`) and `weight_update` (`BoostAODE` | `AdaBoost`) hyperparameters to the boosted ensembles. Their defaults are the previous behaviour, so results computed without them are the same as with 1.1.4. `pyclassifiers` stays at 1.0.6.

## [1.1.4] - 2026-11-08

### Fixed

- **`b_grid experiment` stores the same result as `b_main`** ([#8](https://gitea.rmontanana.es/rmontanana/Platform/issues/8), [#9](https://gitea.rmontanana.es/rmontanana/Platform/issues/9)). Both programs now run a fold with the same function (`run_fold`, `src/main/FoldRun.cpp`) and build the result of a dataset with the same function (`build_partial_result`, `src/main/FoldResult.cpp`). Their JSON files are identical field by field except dates and times; `tests/parity/run_parity.sh` checks it. Before this release, `b_grid experiment`:
  - stored `confusion_matrices` as `[]` and no `confusion_matrices_train`;
  - stored the folds in the order the tasks arrived, so they could not be paired with `b_main` or with another run. They are now sorted seed × fold, in the order the seeds were given;
  - stored `notes` as `[]`; the notes now carry the `b_main` prefix `Seed: s Fold: f:`;
  - stored `score_train` as 0 and ignored `--no-train-score`;
  - **ignored `--score`**: it always computed accuracy, even when the file said `roc-auc-ovr`;
  - predicted with `predict()` instead of the argmax of `predict_proba()`;
  - did not accept `--graph` or `--generate-fold-files`.
- **A failing task stops `b_grid`.** An exception in a worker left the manager waiting forever, or let `mpirun` kill the job without saying which task failed. The worker now prints the task, dataset, seed, fold and message and calls `MPI_Abort`. BayesNet 1.4.3 throws where 1.4.2 returned NaN, so this is needed before running it with `b_grid`.
- **`--generate-fold-files` throws when it cannot write** the fold file (for instance, when `datasets_experiment/` is missing), instead of silently writing nothing.

### Changed

- **What the times measure, in both programs.** `times_train` is `fit` alone, without the train/test split. `times_test` is `predict_proba` of the test partition alone, without building `Scores` and the confusion matrix. Times are therefore lower than in earlier releases and are not comparable with them.
- **The confusion matrix of `Scores` is one `torch::bincount`** instead of a loop of `item<int>()` per instance. The counts are the same.
- **MPI transport of `b_grid`.**
  - `Task_Result` gains `seed`, `score_train`, `has_train`, `n_classes`, `notes_len` and `graph_len`.
  - The confusion matrices, the notes and the graph travel in messages that follow `TAG_RESULT` from the same worker: `TAG_CONFUSION`, `TAG_CONFUSION_TRAIN`, `TAG_NOTES` and `TAG_GRAPH`.
  - `b_grid search` leaves the new fields at 0 and sends nothing else.
- **Dependencies.** `bayesnet/1.4.3`, which fixes [BayesNet#48](https://gitea.rmontanana.es/rmontanana/BayesNet/issues/48): the boosted ensembles no longer keep the model AdaBoost rejects. A rejected first model gave NaN probabilities and always class 0. `pyclassifiers/1.0.6` is unchanged (`force=True`).
- `TestPlatform` expects Platform 1.1.4 and BayesNet 1.4.3.

### Tests

- New `TestFoldResult.cpp`:
  - seed × fold order with unsorted seeds, and rejection of missing, duplicated and unknown folds;
  - the vectorized confusion matrix against a plain count, with a class absent from the test partition, and the JSON format of `Scores::get_confusion_matrix_json(true)`;
  - the fields of the result: notes with their prefix, matrices only when discretized, and no `confusion_matrices_train` with `--no-train-score`.
- New `tests/parity/run_parity.sh` compares `b_main` and `mpirun -np 3 b_grid experiment` on iris, ecoli and diabetes. Six cases:
  - `XBAODE` and `XBA2DE` (with notes);
  - `--no-train-score`;
  - `roc-auc-ovr`;
  - `TANLd` on continuous data;
  - `--graph`.
  
  It also checks that a failing task stops `b_grid` and names the task.

## [1.1.3] - 2026-11-07

### Changed

- Dependencies: `bayesnet/1.4.2` and `pyclassifiers/1.0.6` (built against it). BayesNet 1.4.2 fixes [BayesNet#47](https://gitea.rmontanana.es/rmontanana/BayesNet/issues/47): the X family (`XA1DE`, `XA2DE`, `XBAODE`, `XBA2DE`) sized its probability tables with the training maxima instead of the `states` map Platform passes to `fit`, so a value present only in the test partition was read out of range — the segfault of `b_grid` with `XA1DE` on `splice`, and silent garbage elsewhere. Results only change where some feature had a value above its training maximum; the model versions move (`XA1DE`/`XA2DE` 1.0.1, `XBAODE` 0.9.8, `XBA2DE` 0.9.10) so results computed with the fix can be told apart.
- Since 1.1.2 (commit 2c78599): `bayesnet/1.4.1` and `pyclassifiers/1.0.5`, where `getNumberOfStates()` returns `long` (the number of probability cells for the X family); the experimental `ExpEnsemble` and `XSpode` follow the signature.
- `TestPlatform` expects Platform 1.1.3 and BayesNet 1.4.2.
- Changes made between 1.1.0 and 1.1.3 that had been left under *Unreleased* (Conan migration, July 2025; `long` sizes, January 2026):
  - **BREAKING**: Changed `n_samples` and `n_features` from `int` to `long` in Dataset class to support larger datasets
  - Updated `getNSamples()` and `getNFeatures()` return types to `long`
  - Updated `PartialResult::setSamples()` and `PartialResult::setFeatures()` parameter types to `long`
  - **BREAKING**: Migrated dependency management from vcpkg to Conan
  - Updated build system to use Conan toolchain files instead of vcpkg
  - Updated `make init` command to use `conan install` instead of `vcpkg install`
  - Modified CMakeLists.txt to use Conan's find_package mechanism
  - Updated documentation in CLAUDE.md to reflect Conan usage

### Added

- `conanfile.py` - Conan recipe for dependency management with all required dependencies
- CMakeUserPresets.json (generated by Conan)
- Support for Conan build profiles (Release/Debug)

### Removed

- `vcpkg.json` - vcpkg manifest file
- `vcpkg-configuration.json` - vcpkg registry configuration
- vcpkg toolchain dependency in build system

### Notes

- The migration maintains compatibility with existing make targets and workflow
- All dependencies now managed through Conan package manager

## [1.1.0] - 2025-07-02

### Added

- **AdaBoost Implementation**: Complete multi-class SAMME AdaBoost classifier with optimization
  - Optimized AdaBoostPredict with 100 estimators as default
  - Enhanced predictProbaSample functionality
  - Full predict_proba support for probabilistic predictions
- **Decision Tree Classifier**: New base classifier implementation with comprehensive tests
- **XA1DE Model Family**: Extended Averaged One-Dependence Estimators
  - XA1DE, XBAODE, XSPODE variants with threading support
  - Complete integration with memory optimization
  - Prior probability computation in prediction
- **Wilcoxon Statistical Test**: Statistical significance testing for model comparison
- **Folder Management**: Enhanced file organization with folder parameter support across tools
  - Added folder parameter to b_best, b_grid, b_main, and b_manage
- **vcpkg Integration**: Package management system integration (now migrated to Conan)

### Enhanced

- **Grid Search System**: Complete refactoring with MPI parallelization
  - Grid experiment functionality with conditional result saving
  - Fixed smoothing problems and dataset ordering
  - Enhanced reporting and summary generation
- **Excel Reporting**: Advanced Excel export capabilities
  - ReportExcelCompared class for side-by-side result comparison
  - Enhanced formatting with colors and fixed headers
  - Automatic file opening after generation
- **Results Management**: Comprehensive result handling and validation
  - JSON schema validation for result format integrity
  - Improved console reporting with classification reports
  - Pagination support for large result sets
- **Statistical Analysis**: Enhanced statistical testing and reporting
  - AUC (Area Under Curve) computation and reporting
  - Confusion matrix generation and visualization
  - Classification reports with color coding

### Performance Improvements

- Optimized AdaBoost training and prediction algorithms
- Enhanced memory management in XA1DE implementations
- Improved discretization algorithms with MDLP integration
- Faster ROC-AUC computation for binary classification problems

### Developer Experience

- **Testing Framework**: Comprehensive test suite with Catch2
- **Build System**: Streamlined CMake configuration with dependency management
- **Documentation**: Enhanced project documentation and build instructions
- **Code Quality**: Refactored codebase with improved error handling and logging

### Bug Fixes

- Fixed predict_proba implementations across multiple classifiers
- Resolved grid search dataset ordering issues  
- Fixed Excel report formatting and column width problems
- Corrected time output formatting in various tools
- Fixed memory leaks and stability issues in model implementations

## [1.0.0] - 2024-01-09

### Initial Release

- **Core Framework**: Machine learning experimentation platform for Bayesian Networks
- **Basic Classifiers**: Initial set of Bayesian network classifiers
- **Experiment Management**: Basic experiment orchestration and result storage
- **Dataset Support**: ARFF file format support with discretization
- **Build System**: CMake-based build system with external library integration
- **Command Line Tools**: Initial versions of b_main, b_best, b_list utilities
