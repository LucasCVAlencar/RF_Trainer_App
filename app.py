"""Application entry point and workflow orchestration."""

import queue
import shutil
import sys
import threading
import traceback
from pathlib import Path
from tkinter import Tk, messagebox, ttk
from types import TracebackType
from typing import List, Type

import dojo
from service.model_training import FoldResult
from ui.configuration_tab import ConfigurationTab, TrainingSettings
from ui.results_tab import ResultsTab
from ui.start_tab import StartTab
from ui.styles import configure_styles


class RandomForestApp:
    def __init__(self, root: Tk) -> None:
        self.root = root
        self.root.title("Random Forest Trainer")
        application_directory = Path(
            getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)
        )
        icon_path = application_directory / "RF_icon.ico"
        if icon_path.exists():
            self.root.iconbitmap(str(icon_path))
        self.root.geometry("1100x780")
        self.root.minsize(860, 620)
        self.root.report_callback_exception = self._report_callback_exception
        configure_styles(root)
        self.worker_messages: queue.Queue = queue.Queue()

        self.notebook = ttk.Notebook(root)
        self.start_tab = StartTab(self.notebook, self._show_configuration)
        self.configuration_tab = ConfigurationTab(
            self.notebook, self._start_training
        )
        self.results_tab = ResultsTab(self.notebook)
        self.notebook.add(self.start_tab, text="Start")
        self.notebook.add(self.configuration_tab, text="Configuration")
        self.notebook.add(self.results_tab, text="Results")
        self.notebook.pack(fill="both", expand=True)
        self.notebook.tab(self.configuration_tab, state="disabled")
        self.notebook.tab(self.results_tab, state="disabled")

    def _report_callback_exception(
        self,
        exception: Type[BaseException],
        value: BaseException,
        traceback_object: TracebackType,
    ) -> None:
        traceback.print_exception(exception, value, traceback_object)
        messagebox.showerror(
            "Application error",
            "{}: {}".format(exception.__name__, value),
        )

    def _show_configuration(self) -> None:
        self.notebook.tab(self.configuration_tab, state="normal")
        self.notebook.select(self.configuration_tab)

    def _start_training(
        self, settings: TrainingSettings, output_directory: Path
    ) -> None:
        try:
            input_csv, input_columns, target_columns = self.start_tab.get_selection()
        except ValueError as error:
            messagebox.showerror("No data", str(error))
            return

        generated_files = (
            output_directory / "cleaned_dataset.pkl",
            output_directory / "final_model.joblib",
        )
        folds_directory = output_directory / "folds"
        if any(path.exists() for path in generated_files) or folds_directory.exists():
            overwrite = messagebox.askyesno(
                "Overwrite output?",
                "This output folder already contains results from this application. "
                "Do you want to overwrite them?",
            )
            if not overwrite:
                self.configuration_tab.set_status(
                    "Choose another output folder."
                )
                return
            if folds_directory.exists():
                shutil.rmtree(folds_directory)
            for generated_file in generated_files:
                if generated_file.exists():
                    generated_file.unlink()

        self.configuration_tab.set_busy(True)
        self.configuration_tab.set_progress(0, settings.n_folds)
        self.configuration_tab.set_status(
            "Preparing cleaned data and cross-validation folds..."
        )
        worker = threading.Thread(
            target=self._train_worker,
            args=(
                settings,
                input_columns,
                target_columns,
                output_directory,
                input_csv,
            ),
            daemon=True,
        )
        worker.start()
        self.root.after(100, self._poll_training)

    def _train_worker(
        self,
        settings: TrainingSettings,
        input_columns: List[str],
        target_columns: List[str],
        output_directory: Path,
        input_csv: str,
    ) -> None:
        try:
            pickle_path = output_directory / "cleaned_dataset.pkl"
            dojo.clean_dataset(input_csv, pickle_path)
            fold_directories = dojo.prepare_folds(
                input_pickle=pickle_path,
                output_directory=output_directory / "folds",
                n_folds=settings.n_folds,
                test_pct=settings.test_pct,
                random_state=settings.random_state,
            )
            model_output_path = output_directory / "final_model.joblib"
            results, general_result = dojo.train_model(
                fold_directories=fold_directories,
                input_columns=input_columns,
                target_columns=target_columns,
                n_estimators=settings.n_estimators,
                min_samples_leaf=settings.min_samples_leaf,
                min_samples_split=settings.min_samples_split,
                max_depth=settings.max_depth,
                max_features=settings.max_features,
                criterion=settings.criterion,
                bootstrap=settings.bootstrap,
                random_state=settings.random_state,
                progress_callback=lambda done, total: self.worker_messages.put(
                    ("progress", done, total)
                ),
                model_output_path=model_output_path,
            )
            self.worker_messages.put(
                (
                    "complete",
                    results,
                    general_result,
                    str(model_output_path),
                )
            )
        except Exception as error:
            self.worker_messages.put(("error", str(error)))

    def _poll_training(self) -> None:
        try:
            while True:
                message = self.worker_messages.get_nowait()
                if message[0] == "progress":
                    _, completed, total = message
                    self.configuration_tab.set_progress(completed, total)
                    self.configuration_tab.set_status(
                        "Training fold {} of {}...".format(completed, total)
                    )
                elif message[0] == "complete":
                    self.configuration_tab.set_busy(False)
                    general_result = message[2]
                    test_metrics = "; ".join(
                        "{}: MAE {:.4f} | R² {}".format(
                            target,
                            mae,
                            (
                                "N/A"
                                if general_result.test.r2_by_target[target]
                                is None
                                else "{:.4f}".format(
                                    general_result.test.r2_by_target[target]
                                )
                            ),
                        )
                        for target, mae in general_result.test.mae_by_target.items()
                    )
                    self.configuration_tab.set_status(
                        "Training complete. General test metrics: {}; "
                        "model saved to {}.".format(
                            test_metrics, message[3]
                        )
                    )
                    self.results_tab.show_results(message[1], message[2])
                    self.notebook.tab(self.results_tab, state="normal")
                    self.notebook.select(self.results_tab)
                    return
                elif message[0] == "error":
                    self.configuration_tab.set_busy(False)
                    self.configuration_tab.set_status("Training failed.")
                    messagebox.showerror("Training failed", message[1])
                    return
        except queue.Empty:
            self.root.after(100, self._poll_training)


def main() -> None:
    root = Tk()
    RandomForestApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
