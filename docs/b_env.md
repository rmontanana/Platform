# `b_env` — create and check the configuration

Every Platform command reads its configuration from a `.env` file in the
directory it is run from (see [configuration.md](configuration.md)). `b_env`
writes that file by asking for each key, and checks that the configuration is
valid and that the datasets it points to can be read.

```
b_env [--check] [--yes] [--set key=value]... [--load-all] [--force]
```

| Option | Description |
|--------|-------------|
| *(none)* | Ask for every key, check the answers and the datasets, and write `.env`. |
| `--check` | Check the existing `.env` and the datasets. Writes nothing. |
| `-y, --yes` | Ask nothing: keep the current values, or the defaults if there is no `.env`. |
| `--set key=value` | Give a value without being asked. Can be repeated. |
| `--load-all` | Load every dataset in the check, not only the first one. |
| `--force` | Write `.env` even if the datasets cannot be read. |

The exit status is 0 when the configuration is valid and its datasets can be
read, and 1 otherwise.

## Create the configuration

Run it in the directory of the experiment:

```bash
$ cd my_experiment
$ b_env
```

```
Creating .env in /home/user/my_experiment
Press Enter to keep the value in brackets.

platform: Name of this machine, written in every result file
  [myhost]:

source_data: Format of the datasets: Arff, Surcov (CSV) and Tanveer (R data) use a catalog all.txt; CsvJSON, one CSV and one <name>_metadata.json per dataset
  values: Arff, Tanveer, Surcov, CsvJSON, Test
  [CsvJSON]:
...
Checking the datasets (CsvJSON)
  + 40 datasets found in datasets/
  + adult loaded: 48842 samples, 14 features, 2 classes
.env written in /home/user/my_experiment
```

* The value in brackets is the one of the current `.env`. If there is none, it
  is a default; for `platform` it is the host name, and for `source_data` what
  the directory shows (`datasets/all.txt`, `data/all.txt`, or a folder with
  `*_metadata.json` files).
* An answer that is not valid is explained and asked again. `model` has to be
  one of the models of the build; `seeds`, a list such as `[42, 123, 456]`.
* `csv_json_path` is only asked when `source_data` is `CsvJSON`.
* If there was a `.env`, the previous one is kept as `.env.bak`.

## What is checked in the datasets

1. The catalog (`all.txt`) or the metadata files are read and at least one
   dataset is found.
2. Every dataset has its data file (`<name>.arff`, `<name>.csv` or
   `<name>_R.dat`). The ones without it are listed.
3. The first dataset is loaded, and its samples, features and classes are
   shown. With `--load-all`, all of them are.

If the check fails, `b_env` asks whether to save the configuration anyway;
with `--yes` it does not save it unless `--force` is given.

## Check an existing configuration

```bash
$ b_env --check
```

```
Checking .env in /home/user/my_experiment
  x score=f1: must be one of {accuracy, roc-auc-ovr}
  x smooth_strat: missing (Default smoothing of the Bayesian network classifiers)
2 problem(s) in .env; the datasets were not checked
```

Unlike the other commands, which stop at the first problem, `--check` lists
all of them: unknown keys, missing keys and values that are not valid.

## Without questions

For scripts, give the values that differ from the defaults:

```bash
$ b_env --yes --set platform=cluster --set source_data=CsvJSON --set csv_json_path=datasets \
        --set 'seeds=[42, 123, 456, 789, 1024]' --set discretize=1 --set discretize_algo=pkilog
```
