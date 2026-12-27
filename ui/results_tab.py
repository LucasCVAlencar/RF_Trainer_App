"""Fold selector and training, validation, and test result charts."""

import math
import textwrap
from tkinter import Canvas, StringVar, ttk
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.cbook import boxplot_stats
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from service.model_training import FoldResult, GeneralResult, SplitResult


class ResultsTab(ttk.Frame):
    GLOBAL_LABEL = "Global"

    def __init__(self, parent: ttk.Notebook) -> None:
        super().__init__(parent, padding=8)
        self.fold_selector = StringVar(master=self)
        self.fold_options: Dict[str, FoldResult] = {}
        self.fold_results: List[FoldResult] = []
        self.general_result: Optional[GeneralResult] = None
        self.importance_frame: Optional[ttk.Frame] = None
        self.importance_target = StringVar(master=self, value="All targets")
        self.importance_entries: List[tuple] = []
        self.importance_title = ""
        self.importance_chart_frame: Optional[ttk.Frame] = None
        self.result_frames: Dict[str, Dict[str, ttk.Frame]] = {}
        self._build()

    def _build(self) -> None:
        ttk.Label(self, text="Model results", style="PageTitle.TLabel").pack(
            anchor="w", padx=8, pady=(4, 10)
        )
        fold_controls = ttk.Frame(self)
        fold_controls.pack(fill="x", padx=8, pady=(0, 10))
        ttk.Label(fold_controls, text="View fold:", style="Section.TLabel").pack(
            side="left", padx=(0, 8)
        )
        self.fold_dropdown = ttk.Combobox(
            fold_controls,
            textvariable=self.fold_selector,
            state="readonly",
            width=14,
        )
        self.fold_dropdown.pack(side="left")
        self.fold_dropdown.bind("<<ComboboxSelected>>", self._on_fold_selected)
        self.summary_text = StringVar(master=self)
        ttk.Label(
            self,
            textvariable=self.summary_text,
            style="Subtitle.TLabel",
            justify="left",
            wraplength=1000,
        ).pack(anchor="w", padx=8, pady=(0, 10))

        self.results_notebook = ttk.Notebook(self)
        self.results_notebook.pack(fill="both", expand=True)
        for split_name, title in (
            ("train", "Training"),
            ("validation", "Validation"),
            ("test", "Test"),
        ):
            split_frame = ttk.Frame(self.results_notebook)
            self.results_notebook.add(split_frame, text=title)
            chart_notebook = ttk.Notebook(split_frame)
            chart_notebook.pack(fill="both", expand=True)

            scatter_frame = ttk.Frame(chart_notebook)
            mae_frame = ttk.Frame(chart_notebook)
            chart_notebook.add(scatter_frame, text="Scatter plots")
            chart_notebook.add(mae_frame, text="MAE")
            self.result_frames[split_name] = {
                "scatter": scatter_frame,
                "mae": mae_frame,
            }
        self.importance_frame = ttk.Frame(self.results_notebook)
        self.results_notebook.add(
            self.importance_frame, text="Permutation importance"
        )

    def show_results(
        self, results: List[FoldResult], general_result: GeneralResult
    ) -> None:
        if not results:
            raise ValueError("No fold results are available to display.")

        self.fold_results = results
        self.general_result = general_result
        test = general_result.test
        target_columns = list(test.mae_by_target)
        test_metrics = []
        validation_metrics = []
        for target in target_columns:
            test_r2 = test.r2_by_target[target]
            test_metrics.append(
                "{}: MAE {:.4f} | R² {}".format(
                    target,
                    test.mae_by_target[target],
                    "N/A" if test_r2 is None else "{:.4f}".format(test_r2),
                )
            )
            validation_maes = [
                result.splits["validation"].mae_by_target[target]
                for result in results
            ]
            validation_r2 = [
                result.splits["validation"].r2_by_target[target]
                for result in results
                if result.splits["validation"].r2_by_target[target] is not None
            ]
            mae_mean = sum(validation_maes) / len(validation_maes)
            mae_std = self._population_std(validation_maes, mae_mean)
            r2_text = "N/A"
            if validation_r2:
                r2_mean = sum(validation_r2) / len(validation_r2)
                r2_std = self._population_std(validation_r2, r2_mean)
                r2_text = "{:.4f} ± {:.4f}".format(r2_mean, r2_std)
            validation_metrics.append(
                "{}: MAE {:.4f} ± {:.4f} | R² {}".format(
                    target, mae_mean, mae_std, r2_text
                )
            )
        self.summary_text.set(
            "General model (all development data, test held out)\n"
            "Test metrics by target:\n{}\n"
            "Fold validation metrics (mean ± std) by target:\n{}".format(
                "\n".join(test_metrics),
                "\n".join(validation_metrics),
            )
        )
        self.fold_options = {
            "Fold {:02d}".format(result.fold_number): result for result in results
        }
        fold_labels = [self.GLOBAL_LABEL] + list(self.fold_options)
        self.fold_dropdown.configure(values=fold_labels)
        self.fold_selector.set(self.GLOBAL_LABEL)
        self._render_selected_fold()

    @staticmethod
    def _population_std(values: List[float], mean: float) -> float:
        return math.sqrt(
            sum((value - mean) ** 2 for value in values) / len(values)
        )

    def _on_fold_selected(self, _event: object) -> None:
        self._render_selected_fold()

    def _render_selected_fold(self) -> None:
        if self.fold_selector.get() == self.GLOBAL_LABEL:
            self._render_global_results()
            self._render_global_importance()
            return

        selected_fold = self.fold_options.get(self.fold_selector.get())
        if selected_fold is None:
            return

        for split_name, chart_frames in self.result_frames.items():
            scatter_frame = chart_frames["scatter"]
            mae_frame = chart_frames["mae"]
            for frame in (scatter_frame, mae_frame):
                for child in frame.winfo_children():
                    child.destroy()
            self._draw_scatter_results(
                scatter_frame, selected_fold, split_name
            )
            self._draw_mae_results(
                mae_frame, self.fold_results, selected_fold, split_name
            )
        self._render_fold_importance(selected_fold)

    def _render_global_results(self) -> None:
        for split_name, chart_frames in self.result_frames.items():
            scatter_frame = chart_frames["scatter"]
            mae_frame = chart_frames["mae"]
            for frame in (scatter_frame, mae_frame):
                for child in frame.winfo_children():
                    child.destroy()
            self._draw_global_scatter_results(scatter_frame, split_name)
            self._draw_mae_results(
                mae_frame, self.fold_results, None, split_name
            )

    def _render_fold_importance(self, selected_fold: FoldResult) -> None:
        self._render_importance(
            [
                ("Fold {:02d}".format(selected_fold.fold_number),
                 selected_fold.splits["validation"])
            ],
            "Validation permutation importance",
        )

    def _render_global_importance(self) -> None:
        if self.general_result is None:
            return
        entries = [
            (
                "Fold {:02d}".format(result.fold_number),
                result.splits["validation"],
            )
            for result in self.fold_results
        ]
        entries.append(("General test", self.general_result.test))
        self._render_importance(entries, "Permutation importance: folds and general model")

    def _render_importance(
        self, entries: List[tuple], title: str
    ) -> None:
        if self.importance_frame is None:
            return
        for child in self.importance_frame.winfo_children():
            child.destroy()
        self.importance_entries = entries
        self.importance_title = title
        target_columns = list(entries[0][1].actual)
        controls = ttk.Frame(self.importance_frame)
        controls.pack(fill="x", padx=8, pady=(8, 0))
        ttk.Label(controls, text="Target:", style="Section.TLabel").pack(
            side="left", padx=(0, 8)
        )
        target_selector = ttk.Combobox(
            controls,
            textvariable=self.importance_target,
            values=["All targets"] + target_columns,
            state="readonly",
            width=24,
        )
        target_selector.pack(side="left")
        target_selector.bind(
            "<<ComboboxSelected>>", self._on_importance_target_selected
        )
        if self.importance_target.get() not in ["All targets"] + target_columns:
            self.importance_target.set("All targets")
        self.importance_chart_frame = ttk.Frame(self.importance_frame)
        self.importance_chart_frame.pack(fill="both", expand=True)
        self._refresh_importance_chart()

    def _on_importance_target_selected(self, _event: object) -> None:
        self._refresh_importance_chart()

    def _refresh_importance_chart(self) -> None:
        if self.importance_chart_frame is None:
            return
        for child in self.importance_chart_frame.winfo_children():
            child.destroy()
        self._draw_importance_chart(
            self.importance_chart_frame,
            self.importance_entries,
            self.importance_title,
            self.importance_target.get(),
        )

    def _draw_importance_chart(
        self,
        parent: ttk.Frame,
        entries: List[tuple],
        title: str,
        target: str,
    ) -> None:
        available_entries = [
            (label, split)
            for label, split in entries
            if (
                split.permutation_importance_mean_by_target.get(target)
                if target != "All targets"
                else split.permutation_importance_mean
            )
        ]
        if not available_entries:
            ttk.Label(
                parent,
                text="Permutation importance is not available.",
                style="Subtitle.TLabel",
            ).pack(anchor="w", padx=16, pady=16)
            return

        def importance_maps(
            split: SplitResult,
        ) -> tuple:
            if target == "All targets":
                return (
                    split.permutation_importance_mean,
                    split.permutation_importance_std,
                )
            return (
                split.permutation_importance_mean_by_target[target],
                split.permutation_importance_std_by_target[target],
            )

        first_mean, _ = importance_maps(available_entries[0][1])
        feature_names = list(first_mean)
        values = [
            [
                importance_maps(split)[0].get(feature, 0.0)
                for feature in feature_names
            ]
            for _, split in available_entries
        ]
        figure = Figure(
            figsize=(10, max(5, 0.45 * len(feature_names) + 2.8)),
            constrained_layout=True,
            facecolor="#FFFFFF",
        )
        axis = figure.add_subplot(1, 1, 1)
        positions = list(range(len(feature_names)))
        bar_height = 0.8 / len(available_entries)
        colors = matplotlib.colormaps["tab10"].resampled(
            len(available_entries)
        )
        for entry_index, ((label, split), entry_values) in enumerate(
            zip(available_entries, values)
        ):
            offset = (
                entry_index - (len(available_entries) - 1) / 2
            ) * bar_height
            axis.barh(
                [position + offset for position in positions],
                entry_values,
                height=bar_height,
                xerr=[
                    importance_maps(split)[1].get(feature, 0.0)
                    for feature in feature_names
                ],
                color=colors(entry_index),
                alpha=0.75,
                label=label,
                capsize=2,
            )
        axis.set_yticks(positions, feature_names)
        axis.set_title(
            "{} — {}".format(
                title, target if target != "All targets" else "mean across targets"
            )
        )
        axis.set_xlabel("Mean decrease in R² after permutation")
        axis.axvline(0, color="#64748B", linewidth=0.8)
        axis.grid(True, axis="x", alpha=0.22, color="#94A3B8")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
        self._embed_figure(parent, figure)

    def _draw_global_scatter_results(
        self, parent: ttk.Frame, split_name: str
    ) -> None:
        target_columns = list(self.fold_results[0].splits[split_name].actual)
        scatter_columns = 2 if len(target_columns) > 1 else 1
        scatter_rows = (len(target_columns) + scatter_columns - 1) // scatter_columns
        figure = Figure(
            figsize=(10, max(5, 3.6 * scatter_rows)),
            constrained_layout=False,
            facecolor="#FFFFFF",
        )
        grid = figure.add_gridspec(
            scatter_rows, scatter_columns, hspace=0.42, wspace=0.32
        )
        colors = matplotlib.colormaps["tab10"].resampled(len(self.fold_results))

        for index, target in enumerate(target_columns):
            axis = figure.add_subplot(
                grid[index // scatter_columns, index % scatter_columns]
            )
            all_values = []
            for fold_index, fold in enumerate(self.fold_results):
                selected_split = fold.splits[split_name]
                actual_values = selected_split.actual[target]
                predicted_values = selected_split.predicted[target]
                all_values.extend(actual_values)
                all_values.extend(predicted_values)
                axis.scatter(
                    actual_values,
                    predicted_values,
                    alpha=0.7,
                    s=18,
                    color=colors(fold_index),
                    edgecolors="white",
                    linewidths=0.3,
                    label="Fold {:02d}".format(fold.fold_number),
                )
            lower = min(all_values)
            upper = max(all_values)
            if lower == upper:
                margin = max(abs(lower) * 0.05, 1)
                lower -= margin
                upper += margin
            axis.plot(
                [lower, upper],
                [lower, upper],
                linestyle="--",
                color="#64748B",
                linewidth=1.5,
                label="Perfect prediction",
            )
            axis.set_title("{} — {} (Global)".format(split_name.title(), target))
            axis.set_xlabel("Actual")
            axis.set_ylabel("Predicted")
            axis.grid(True, alpha=0.22, color="#94A3B8")
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.legend(frameon=False, fontsize=8)

        figure.subplots_adjust(left=0.08, right=0.96, top=0.92, bottom=0.1)
        self._embed_figure(parent, figure)

    def _draw_scatter_results(
        self,
        parent: ttk.Frame,
        selected_fold: FoldResult,
        split_name: str,
    ) -> None:
        selected_split = selected_fold.splits[split_name]
        target_columns = list(selected_split.actual)
        scatter_columns = 2 if len(target_columns) > 1 else 1
        scatter_rows = (len(target_columns) + scatter_columns - 1) // scatter_columns
        figure = Figure(
            figsize=(10, max(5, 3.6 * scatter_rows)),
            constrained_layout=False,
            facecolor="#FFFFFF",
        )
        grid = figure.add_gridspec(
            scatter_rows, scatter_columns, hspace=0.42, wspace=0.32
        )

        for index, target in enumerate(target_columns):
            axis = figure.add_subplot(
                grid[index // scatter_columns, index % scatter_columns]
            )
            actual_values = selected_split.actual[target]
            predicted_values = selected_split.predicted[target]
            axis.scatter(
                actual_values,
                predicted_values,
                alpha=0.7,
                s=18,
                color="#3468D4",
                edgecolors="white",
                linewidths=0.3,
            )
            lower = min(min(actual_values), min(predicted_values))
            upper = max(max(actual_values), max(predicted_values))
            if lower == upper:
                margin = max(abs(lower) * 0.05, 1)
                lower -= margin
                upper += margin
            axis.plot(
                [lower, upper],
                [lower, upper],
                linestyle="--",
                color="#F08A5D",
                linewidth=1.5,
            )
            r2 = selected_split.r2_by_target[target]
            r2_text = "N/A" if r2 is None else "{:.3f}".format(r2)
            axis.set_title(
                "{} — {} (Fold {:02d})\nMAE {:.3f} | R² {}".format(
                    split_name.title(),
                    target,
                    selected_fold.fold_number,
                    selected_split.mae_by_target[target],
                    r2_text,
                )
            )
            axis.set_xlabel("Actual")
            axis.set_ylabel("Predicted")
            axis.grid(True, alpha=0.22, color="#94A3B8")
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

        figure.subplots_adjust(left=0.08, right=0.96, top=0.92, bottom=0.1)
        self._embed_figure(parent, figure)

    def _draw_mae_results(
        self,
        parent: ttk.Frame,
        results: List[FoldResult],
        selected_fold: Optional[FoldResult],
        split_name: str,
    ) -> None:
        if selected_fold is None:
            self._draw_global_mae_results(parent, results, split_name)
            return

        target_columns = list(results[0].splits[split_name].mae_by_target)
        selected_split = (
            selected_fold.splits[split_name] if selected_fold is not None else None
        )
        global_view = selected_fold is None
        log_scale = len(target_columns) > 1
        figure = Figure(
            figsize=(8, max(5.2, 0.45 * len(target_columns) + 3.2)),
            constrained_layout=False,
            facecolor="#FFFFFF",
        )
        box_axis = figure.add_subplot(1, 1, 1)
        all_mae_values = [
            fold.splits[split_name].mae_by_target[target]
            for fold in results
            for target in target_columns
        ]
        positive_maes = [value for value in all_mae_values if value > 0]
        zero_floor = min(positive_maes) / 10 if positive_maes else 1e-12
        if zero_floor == 0:
            zero_floor = min(positive_maes)

        fold_maes_by_target = [
            [
                max(fold.splits[split_name].mae_by_target[target], zero_floor)
                if log_scale
                else fold.splits[split_name].mae_by_target[target]
                for fold in results
            ]
            for target in target_columns
        ]
        box_axis.boxplot(
            fold_maes_by_target,
            vert=False,
            patch_artist=True,
            boxprops={"facecolor": "#DCE7F7", "edgecolor": "#3468D4"},
            medianprops={"color": "#F08A5D", "linewidth": 2},
            whiskerprops={"color": "#64748B"},
            capprops={"color": "#64748B"},
            flierprops={
                "markerfacecolor": "#3468D4",
                "markeredgecolor": "#3468D4",
                "alpha": 0.65,
            },
        )
        colors = matplotlib.colormaps["tab10"].resampled(len(results))
        if global_view:
            for fold_index, fold in enumerate(results):
                for position, target in enumerate(target_columns, start=1):
                    fold_mae = fold.splits[split_name].mae_by_target[target]
                    box_axis.scatter(
                        [
                            max(fold_mae, zero_floor)
                            if log_scale
                            else fold_mae
                        ],
                        [position],
                        color=colors(fold_index),
                        edgecolors="#FFFFFF",
                        linewidths=0.8,
                        marker="D",
                        s=48,
                        zorder=3,
                        label=(
                            "Fold {:02d}".format(fold.fold_number)
                            if position == 1
                            else "_nolegend_"
                        ),
                    )
        else:
            for position, target in enumerate(target_columns, start=1):
                selected_mae = selected_split.mae_by_target[target]
                box_axis.scatter(
                    [max(selected_mae, zero_floor) if log_scale else selected_mae],
                    [position],
                    color="#F08A5D",
                    edgecolors="#FFFFFF",
                    linewidths=0.8,
                    marker="D",
                    s=48,
                    zorder=3,
                    label=(
                        "Fold {:02d}".format(selected_fold.fold_number)
                        if position == 1
                        else "_nolegend_"
                    ),
                )
        box_axis.set_yticks(
            list(range(1, len(target_columns) + 1)), target_columns
        )
        box_axis.set_title(
            "Global MAE by output across folds"
            if global_view and log_scale
            else "Global MAE across folds"
            if global_view
            else "MAE by output across folds"
            if log_scale
            else "MAE across folds"
        )
        box_axis.set_xlabel("MAE (log scale)" if log_scale else "MAE")
        if log_scale:
            box_axis.set_xscale("log")
            plotted_maes = [
                value for target_values in fold_maes_by_target for value in target_values
            ]
            minimum_mae = min(plotted_maes)
            maximum_mae = max(plotted_maes)
            if minimum_mae == maximum_mae:
                if not positive_maes:
                    tick_values = [zero_floor]
                    box_axis.set_xlim(zero_floor / 2, zero_floor * 2)
                else:
                    tick_values = [
                        minimum_mae / 1.2,
                        minimum_mae,
                        maximum_mae * 1.2,
                    ]
                    box_axis.set_xlim(minimum_mae / 1.4, maximum_mae * 1.4)
            else:
                log_minimum = math.log(minimum_mae)
                log_maximum = math.log(maximum_mae)
                tick_values = [
                    math.exp(
                        log_minimum
                        + (log_maximum - log_minimum) * index / 3
                    )
                    for index in range(4)
                ]
                margin = (log_maximum - log_minimum) * 0.08
                box_axis.set_xlim(
                    math.exp(log_minimum - margin),
                    math.exp(log_maximum + margin),
                )
            box_axis.xaxis.set_major_locator(FixedLocator(tick_values))

            def format_mae_tick(value: float, _position: int) -> str:
                return "0" if value <= zero_floor else "{:.3g}".format(value)

            box_axis.xaxis.set_major_formatter(FuncFormatter(format_mae_tick))
            box_axis.xaxis.set_minor_formatter(NullFormatter())
        else:
            box_axis.margins(x=0.15)
        statistics_lines = []
        for target, values in zip(target_columns, fold_maes_by_target):
            statistics = boxplot_stats(values, whis=1.5)[0]
            outliers = statistics["fliers"]
            outlier_text = (
                "none"
                if len(outliers) == 0
                else ", ".join("{:.6g}".format(value) for value in outliers)
            )
            statistics_lines.append(
                "{}: median={:.6g} | Q1={:.6g} | Q3={:.6g} | "
                "IQR={:.6g} | whiskers={:.6g} to {:.6g} | outliers={}".format(
                    target,
                    statistics["med"],
                    statistics["q1"],
                    statistics["q3"],
                    statistics["q3"] - statistics["q1"],
                    statistics["whislo"],
                    statistics["whishi"],
                    outlier_text,
                )
            )
        box_axis.grid(True, axis="x", alpha=0.22, color="#94A3B8")
        box_axis.spines["top"].set_visible(False)
        box_axis.spines["right"].set_visible(False)
        box_axis.legend(frameon=False, fontsize=8)
        fold_marker_label = (
            "diamond colors = folds" if global_view else "diamond = selected fold"
        )
        figure.text(
            0.25,
            0.19,
            "Statistics:\n"
            + "\n".join(
                textwrap.fill(line, width=105, subsequent_indent="    ")
                for line in statistics_lines
            ),
            ha="left",
            va="top",
            fontsize=7.5,
            color="#475569",
        )
        figure.text(
            0.25,
            0.05,
            textwrap.fill(
                "Box plot guide: orange line = median | box = IQR (Q1–Q3; "
                "central 50%) | whiskers = non-outlier range (up to 1.5×IQR) "
                "| dots = outliers | " + fold_marker_label,
                width=105,
            ),
            ha="left",
            va="bottom",
            fontsize=7.5,
            color="#475569",
        )
        figure.subplots_adjust(left=0.25, right=0.95, top=0.88, bottom=0.38)
        self._embed_figure(parent, figure)

    def _draw_global_mae_results(
        self,
        parent: ttk.Frame,
        results: List[FoldResult],
        split_name: str,
    ) -> None:
        target_columns = list(results[0].splits[split_name].mae_by_target)
        fold_values = [
            [
                abs(float(predicted) - float(actual))
                for target in target_columns
                for actual, predicted in zip(
                    fold.splits[split_name].actual[target],
                    fold.splits[split_name].predicted[target],
                )
            ]
            for fold in results
        ]
        fold_maes = [
            sum(errors) / len(errors) if errors else 0 for errors in fold_values
        ]
        figure = Figure(
            figsize=(9, max(6.2, 0.45 * len(results) + 4.2)),
            constrained_layout=False,
            facecolor="#FFFFFF",
        )
        box_axis = figure.add_subplot(1, 1, 1)
        colors = matplotlib.colormaps["tab10"].resampled(len(results))
        boxplot = box_axis.boxplot(
            fold_values,
            patch_artist=True,
            widths=0.62,
            boxprops={"edgecolor": "#3468D4"},
            medianprops={"color": "#F08A5D", "linewidth": 2},
            whiskerprops={"color": "#64748B"},
            capprops={"color": "#64748B"},
            flierprops={
                "markerfacecolor": "#3468D4",
                "markeredgecolor": "#3468D4",
                "alpha": 0.65,
            },
        )
        for box, color in zip(boxplot["boxes"], colors.colors):
            box.set_facecolor(color)
            box.set_alpha(0.45)
            box.set_edgecolor(color)
        for position, (mae, color) in enumerate(zip(fold_maes, colors.colors), start=1):
            box_axis.scatter(
                [position],
                [mae],
                color=color,
                edgecolors="#FFFFFF",
                linewidths=0.8,
                marker="D",
                s=48,
                zorder=3,
            )

        box_axis.set_xticks(
            list(range(1, len(results) + 1)),
            ["Fold {:02d}".format(fold.fold_number) for fold in results],
        )
        box_axis.set_title(
            "Global absolute error distribution by fold"
        )
        box_axis.set_ylabel("Absolute error (diamond = MAE)")
        box_axis.margins(y=0.15)

        statistics_lines = []
        for fold, values, mae in zip(results, fold_values, fold_maes):
            statistics = boxplot_stats(values, whis=1.5)[0]
            outliers = statistics["fliers"]
            statistics_lines.append(
                "Fold {:02d}: median={:.5g} | Q1={:.5g} | Q3={:.5g} | "
                "IQR={:.5g} | whiskers={:.5g} to {:.5g} | MAE={:.5g} | "
                "outliers={}".format(
                    fold.fold_number,
                    statistics["med"],
                    statistics["q1"],
                    statistics["q3"],
                    statistics["q3"] - statistics["q1"],
                    statistics["whislo"],
                    statistics["whishi"],
                    mae,
                    len(outliers),
                )
            )
        box_axis.grid(True, axis="y", alpha=0.22, color="#94A3B8")
        box_axis.spines["top"].set_visible(False)
        box_axis.spines["right"].set_visible(False)
        figure.text(
            0.12,
            0.24,
            "Statistics:\n"
            + "\n".join(
                statistics_lines
            ),
            ha="left",
            va="top",
            fontsize=7,
            color="#475569",
        )
        figure.text(
            0.12,
            0.05,
            textwrap.fill(
                "Global box plot guide: each colored box represents one fold; "
                "orange line = median | box = IQR (Q1–Q3; central 50%) | "
                "whiskers = non-outlier range (up to 1.5×IQR) | "
                "dots = outliers | diamond = MAE",
                width=115,
            ),
            ha="left",
            va="bottom",
            fontsize=7.5,
            color="#475569",
        )
        figure.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.36)
        self._embed_figure(parent, figure)

    @staticmethod
    def _embed_figure(parent: ttk.Frame, figure: Figure) -> None:
        container = ttk.Frame(parent)
        container.pack(fill="both", expand=True)
        chart_canvas = Canvas(
            container, highlightthickness=0, background="#F3F6FB"
        )
        scrollbar = ttk.Scrollbar(
            container, orient="vertical", command=chart_canvas.yview
        )
        chart_canvas.configure(yscrollcommand=scrollbar.set)
        chart_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        chart_frame = ttk.Frame(chart_canvas)
        chart_window = chart_canvas.create_window(
            (0, 0), window=chart_frame, anchor="nw"
        )
        chart_frame.bind(
            "<Configure>",
            lambda _event: chart_canvas.configure(
                scrollregion=chart_canvas.bbox("all")
            ),
        )
        chart_canvas.bind(
            "<Configure>",
            lambda event: chart_canvas.itemconfigure(
                chart_window, width=event.width
            ),
        )

        figure_canvas = FigureCanvasTkAgg(figure, master=chart_frame)
        figure_canvas.draw()
        figure_canvas.get_tk_widget().pack(fill="both", expand=True)
