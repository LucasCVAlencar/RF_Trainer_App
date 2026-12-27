import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from dojo import clean_dataset, prepare_folds, train_model


class ServiceTests(unittest.TestCase):
    def test_clean_dataset_removes_missing_and_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_csv = root / "input.csv"
            output_pickle = root / "cleaned.pkl"
            pd.DataFrame(
                {
                    "feature": [1, 1, None, 2],
                    "target": [10, 10, 30, 20],
                }
            ).to_csv(input_csv, index=False)

            result = clean_dataset(input_csv, output_pickle)
            cleaned = pd.read_pickle(result)

            self.assertEqual(result, output_pickle)
            self.assertEqual(len(cleaned), 2)
            self.assertEqual(cleaned["feature"].tolist(), [1.0, 2.0])

    def test_prepare_folds_has_fixed_test_and_disjoint_train_validation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_pickle = root / "cleaned.pkl"
            output_directory = root / "folds"
            pd.DataFrame({"value": range(120)}).to_pickle(input_pickle)

            fold_directories = prepare_folds(
                input_pickle=input_pickle,
                output_directory=output_directory,
                n_folds=3,
                test_pct=10,
            )

            self.assertEqual(len(fold_directories), 3)
            test_partitions = [
                pd.read_csv(path / "test.csv") for path in fold_directories
            ]
            self.assertTrue(test_partitions[0].equals(test_partitions[1]))
            self.assertTrue(test_partitions[1].equals(test_partitions[2]))
            self.assertEqual(len(test_partitions[0]), 12)

            for fold_directory in fold_directories:
                train = pd.read_csv(fold_directory / "train.csv")
                validation = pd.read_csv(fold_directory / "validation.csv")
                test = pd.read_csv(fold_directory / "test.csv")
                self.assertEqual(len(train) + len(validation) + len(test), 120)
                self.assertTrue(set(train["value"]).isdisjoint(validation["value"]))
                self.assertTrue(set(train["value"]).isdisjoint(test["value"]))
                self.assertTrue(set(validation["value"]).isdisjoint(test["value"]))

    def test_prepare_folds_rejects_invalid_fold_count(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_pickle = root / "cleaned.pkl"
            pd.DataFrame({"value": range(10)}).to_pickle(input_pickle)

            with self.assertRaisesRegex(ValueError, "at least 2"):
                prepare_folds(
                    input_pickle=input_pickle,
                    output_directory=root / "folds",
                    n_folds=1,
                    test_pct=10,
                )

    def test_train_model_encodes_categorical_inputs_and_reports_progress(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fold_directories = []
            for fold_number in range(2):
                fold_directory = root / "fold_{:02d}".format(fold_number + 1)
                fold_directory.mkdir()
                fold_directories.append(fold_directory)
                for split_name, start in (
                    ("train", 0),
                    ("validation", 20),
                    ("test", 30),
                ):
                    values = list(range(start, start + 10))
                    pd.DataFrame(
                        {
                            "feature": values,
                            "category": ["even" if value % 2 == 0 else "odd" for value in values],
                            "target": [value * 2 for value in values],
                            "target_secondary": [value * -3 for value in values],
                        }
                    ).to_csv(fold_directory / (split_name + ".csv"), index=False)

            progress = []
            model_path = root / "final_model.joblib"
            results, general_result = train_model(
                fold_directories=fold_directories,
                input_columns=["feature", "category"],
                target_columns=["target", "target_secondary"],
                n_estimators=5,
                min_samples_leaf=1,
                min_samples_split=2,
                max_depth=None,
                max_features=1.0,
                criterion="squared_error",
                bootstrap=True,
                random_state=1,
                progress_callback=lambda done, total: progress.append((done, total)),
                model_output_path=model_path,
            )

            self.assertEqual(len(results), 2)
            self.assertEqual(progress, [(1, 2), (2, 2)])
            for result in results:
                self.assertEqual(len(result.splits["validation"].actual["target"]), 10)
                self.assertGreaterEqual(result.splits["test"].mae, 0)
                validation = result.splits["validation"]
                self.assertEqual(
                    set(validation.mae_by_target),
                    {"target", "target_secondary"},
                )
                self.assertEqual(
                    set(validation.r2_by_target),
                    {"target", "target_secondary"},
                )
                self.assertAlmostEqual(
                    validation.mae,
                    sum(validation.mae_by_target.values()) / 2,
                )
                self.assertTrue(all(value is not None for value in validation.r2_by_target.values()))
                self.assertIsNotNone(validation.r2)
                self.assertEqual(
                    set(validation.permutation_importance_mean),
                    {"feature", "category"},
                )
                self.assertEqual(
                    set(validation.permutation_importance_mean_by_target),
                    {"target", "target_secondary"},
                )
            self.assertGreaterEqual(general_result.test.mae, 0)
            self.assertIsNotNone(general_result.test.r2)
            self.assertEqual(
                set(general_result.test.permutation_importance_mean),
                {"feature", "category"},
            )
            self.assertEqual(
                set(general_result.test.permutation_importance_mean_by_target),
                {"target", "target_secondary"},
            )
            saved_model = joblib.load(model_path)
            self.assertEqual(
                saved_model["model"].named_steps["regressor"].n_estimators, 5
            )
            self.assertEqual(saved_model["input_columns"], ["feature", "category"])
            self.assertEqual(
                saved_model["target_columns"], ["target", "target_secondary"]
            )
            self.assertEqual(saved_model["hyperparameters"]["random_state"], 1)
            self.assertEqual(
                len(saved_model["metrics"]["cross_validation"]),
                len(results),
            )
            self.assertEqual(
                saved_model["metrics"]["test"]["mae"],
                general_result.test.mae,
            )
            self.assertEqual(saved_model["sklearn_version"], sklearn.__version__)
            self.assertEqual(
                set(saved_model["permutation_importance"]["mean"]),
                {"feature", "category"},
            )


if __name__ == "__main__":
    unittest.main()
