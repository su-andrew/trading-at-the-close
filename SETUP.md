# Optiver Trading at the Close Setup

## Environment

Create or update the conda environment from the repo root:

```bash
conda env create -f environment.yml
```

Activate it:

```bash
conda activate optiver-close
```

Run the setup smoke test:

```bash
python scripts/smoke_test_setup.py
```

Expected final line:

```text
setup_ok
```

## Local Competition API

The downloaded `optiver2023/competition*.so` file is compiled for Kaggle's Linux Python
environment, not for local macOS arm64 Python. Because of that, importing the native
competition API locally fails.

For local work, `optiver2023.make_env()` falls back to `public_timeseries_testing_util.py`,
which is configured to use:

- `data/raw/example_test_files/test.csv`
- `data/raw/example_test_files/revealed_targets.csv`
- `data/raw/example_test_files/sample_submission.csv`

On Kaggle, the native competition API should be available, so the same
`import optiver2023` pattern can still be used in the submission notebook.

## Data

The full training file is present at:

```text
data/raw/train.csv
```

The example iterative test files are under:

```text
data/raw/example_test_files/
```
