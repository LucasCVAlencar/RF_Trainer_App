"""Random Forest configuration and training controls."""

from dataclasses import dataclass
from pathlib import Path
from tkinter import BooleanVar, StringVar, filedialog, messagebox, ttk
from typing import Callable, Optional, Union


@dataclass(frozen=True)
class TrainingSettings:
    n_folds: int
    test_pct: float
    n_estimators: int
    min_samples_leaf: int
    min_samples_split: int
    max_depth: Optional[int]
    max_features: Union[str, float]
    criterion: str
    bootstrap: bool
    random_state: int


class ConfigurationTab(ttk.Frame):
    def __init__(
        self,
        parent: ttk.Notebook,
        on_start_training: Callable[[TrainingSettings, Path], None],
    ) -> None:
        super().__init__(parent, padding=16)
        self.on_start_training = on_start_training
        self.output_directory = StringVar(master=self)
        self.fold_count = StringVar(master=self, value="5")
        self.test_pct = StringVar(master=self, value="20")
        self.tree_count = StringVar(master=self, value="100")
        self.min_samples_leaf = StringVar(master=self, value="1")
        self.min_samples_split = StringVar(master=self, value="2")
        self.max_depth = StringVar(master=self, value="")
        self.max_features = StringVar(master=self, value="1.0")
        self.criterion = StringVar(master=self, value="squared_error")
        self.bootstrap = BooleanVar(master=self, value=True)
        self.random_state = StringVar(master=self, value="42")
        self.status_text = StringVar(master=self, value="")
        self._build()

    def _build(self) -> None:
        ttk.Label(
            self,
            text="Configure your model",
            style="PageTitle.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            self,
            text=(
                "K-fold cross-validation uses a fixed test holdout. "
                "Each fold's validation size is determined by the fold count."
            ),
            wraplength=900,
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 18))

        settings = ttk.LabelFrame(self, text="Random Forest parameters", padding=12)
        settings.pack(anchor="nw", fill="x")
        fields = [
            ("Number of folds", self.fold_count),
            ("Test set (%)", self.test_pct),
            ("Number of trees", self.tree_count),
            ("Minimum samples per leaf", self.min_samples_leaf),
            ("Minimum samples to split", self.min_samples_split),
            ("Maximum depth (blank = unlimited)", self.max_depth),
            ("Max features (1.0, sqrt, log2)", self.max_features),
            ("Random seed", self.random_state),
        ]
        for row, (label, variable) in enumerate(fields):
            ttk.Label(settings, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 16), pady=5
            )
            ttk.Entry(settings, textvariable=variable, width=22).grid(
                row=row, column=1, sticky="w", pady=5
            )
        ttk.Label(settings, text="Split criterion").grid(
            row=len(fields), column=0, sticky="w", padx=(0, 16), pady=5
        )
        ttk.Combobox(
            settings,
            textvariable=self.criterion,
            values=("squared_error", "absolute_error", "friedman_mse"),
            state="readonly",
            width=19,
        ).grid(row=len(fields), column=1, sticky="w", pady=5)
        ttk.Checkbutton(
            settings, text="Bootstrap samples", variable=self.bootstrap
        ).grid(row=len(fields) + 1, column=0, columnspan=2, sticky="w", pady=5)

        output_row = ttk.Frame(self)
        output_row.pack(fill="x", pady=(16, 8))
        ttk.Label(output_row, text="Output folder").pack(side="left")
        ttk.Entry(output_row, textvariable=self.output_directory).pack(
            side="left", fill="x", expand=True, padx=8
        )
        ttk.Button(
            output_row, text="Browse...", command=self._browse_output_directory
        ).pack(side="left")

        self.train_button = ttk.Button(
            self,
            text="Start Training",
            command=self._start_training,
            style="Accent.TButton",
        )
        self.train_button.pack(anchor="w", pady=(8, 12))
        self.progress = ttk.Progressbar(self, mode="determinate", maximum=1)
        self.progress.pack(fill="x", pady=(0, 6))
        ttk.Label(self, textvariable=self.status_text).pack(anchor="w")

    def _browse_output_directory(self) -> None:
        selected = filedialog.askdirectory(title="Choose output folder")
        if selected:
            self.output_directory.set(selected)

    def _start_training(self) -> None:
        try:
            settings = self._read_settings()
        except ValueError as error:
            messagebox.showerror("Invalid configuration", str(error))
            return
        output_directory = self.output_directory.get().strip()
        if not output_directory:
            messagebox.showerror(
                "Output folder required", "Choose a folder for the fold CSV files."
            )
            return
        self.on_start_training(settings, Path(output_directory))

    def _read_settings(self) -> TrainingSettings:
        try:
            n_folds = int(self.fold_count.get())
            test_pct = float(self.test_pct.get())
            n_estimators = int(self.tree_count.get())
            min_samples_leaf = int(self.min_samples_leaf.get())
            min_samples_split = int(self.min_samples_split.get())
            max_depth = (
                int(self.max_depth.get()) if self.max_depth.get().strip() else None
            )
            random_state = int(self.random_state.get())
        except ValueError as error:
            raise ValueError("Numeric settings must contain valid numbers.") from error

        if n_folds < 2:
            raise ValueError("Number of folds must be at least 2.")
        if not 0 < test_pct < 100:
            raise ValueError("Test set percentage must be between 0 and 100.")
        if n_estimators < 1:
            raise ValueError("Number of trees must be at least 1.")
        if min_samples_leaf < 1:
            raise ValueError("Minimum samples per leaf must be at least 1.")
        if min_samples_split < 2:
            raise ValueError("Minimum samples to split must be at least 2.")
        if max_depth is not None and max_depth < 1:
            raise ValueError("Maximum depth must be at least 1 or blank.")

        max_features_text = self.max_features.get().strip().lower()
        if max_features_text in ("sqrt", "log2"):
            max_features = max_features_text
        else:
            try:
                max_features = float(max_features_text)
            except ValueError as error:
                raise ValueError(
                    "Max features must be 1.0, sqrt, or log2."
                ) from error
            if not 0 < max_features <= 1:
                raise ValueError(
                    "Numeric max features must be greater than 0 and at most 1."
                )

        return TrainingSettings(
            n_folds=n_folds,
            test_pct=test_pct,
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            max_depth=max_depth,
            max_features=max_features,
            criterion=self.criterion.get(),
            bootstrap=self.bootstrap.get(),
            random_state=random_state,
        )

    def set_busy(self, busy: bool) -> None:
        self.train_button.configure(state="disabled" if busy else "normal")

    def set_progress(self, completed: int, total: int) -> None:
        self.progress.configure(value=completed, maximum=total)

    def set_status(self, text: str) -> None:
        self.status_text.set(text)
