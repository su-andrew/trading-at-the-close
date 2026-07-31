import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import kagglehub  # noqa: F401
import lightgbm  # noqa: F401
import matplotlib  # noqa: F401
import numpy  # noqa: F401
import optiver2023
import pandas  # noqa: F401
import sklearn  # noqa: F401


def main() -> None:
    env = optiver2023.make_env()
    batch_count = 0
    prediction_rows = 0

    for test, revealed_targets, sample_prediction in env.iter_test():
        sample_prediction = sample_prediction.copy()
        sample_prediction['target'] = 0.0
        env.predict(sample_prediction)

        batch_count += 1
        prediction_rows += len(sample_prediction)

        if batch_count == 1:
            print(f'first_test_batch={test.shape}')
            print(f'first_revealed_targets_batch={revealed_targets.shape}')
            print(f'first_prediction_batch={sample_prediction.shape}')

    print(f'batches={batch_count}')
    print(f'prediction_rows={prediction_rows}')
    print('setup_ok')


if __name__ == '__main__':
    main()
