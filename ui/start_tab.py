"""Dataset loading and input/target selection tab."""

from tkinter import BooleanVar, Canvas, StringVar, messagebox, ttk, filedialog
from typing import Callable, Dict, List, Tuple

import pandas as pd
from pandas.api.types import is_numeric_dtype

import dojo


class StartTab(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, on_next: Callable[[], None]) -> None:
        super().__init__(parent, padding=16)
        self.on_next = on_next
        self.dataframe: pd.DataFrame = pd.DataFrame()
        self.csv_path = StringVar(master=self)
        self.status_text = StringVar(master=self, value="Load a CSV file to begin.")
        self.input_vars: Dict[str, BooleanVar] = {}
        self.target_vars: Dict[str, BooleanVar] = {}
        self._build()

    def _build(self) -> None:
        ttk.Label(
            self,
            text="Start with your dataset",
            style="PageTitle.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            self,
            text="Choose a CSV, then select input features and numeric targets.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 18))

        ttk.Label(self, text="Choose CSV file", style="Section.TLabel").pack(
            anchor="w", pady=(0, 6)
        )
        file_row = ttk.Frame(self)
        file_row.pack(fill="x", pady=(0, 8))
        ttk.Entry(file_row, textvariable=self.csv_path).pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(
            file_row, text="Choose file...", command=self._browse_csv
        ).pack(side="left", padx=(8, 0))
        ttk.Button(
            file_row,
            text="Load CSV",
            command=self._load_csv,
            style="Accent.TButton",
        ).pack(side="left", padx=(8, 0))

        self.data_summary = ttk.Label(self, text="", style="Subtitle.TLabel")
        self.data_summary.pack(anchor="w", pady=(0, 8))
        columns_frame = ttk.LabelFrame(self, text="Column selection", padding=8)
        columns_frame.pack(fill="both", expand=True)
        header = ttk.Frame(columns_frame)
        header.pack(fill="x", padx=(4, 20))
        ttk.Label(header, text="Column", width=42).pack(side="left", anchor="w")
        ttk.Label(header, text="Input", width=12).pack(side="left")
        ttk.Label(header, text="Target (numeric regression)", width=30).pack(
            side="left"
        )

        scroll_container = ttk.Frame(columns_frame)
        scroll_container.pack(fill="both", expand=True, pady=(4, 0))
        self.column_canvas = Canvas(
            scroll_container, highlightthickness=0, background="#FFFFFF"
        )
        scrollbar = ttk.Scrollbar(
            scroll_container, orient="vertical", command=self.column_canvas.yview
        )
        self.column_rows = ttk.Frame(self.column_canvas)
        self.column_rows.bind(
            "<Configure>",
            lambda _event: self.column_canvas.configure(
                scrollregion=self.column_canvas.bbox("all")
            ),
        )
        self.column_canvas.create_window(
            (0, 0), window=self.column_rows, anchor="nw"
        )
        self.column_canvas.configure(yscrollcommand=scrollbar.set)
        self.column_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.column_canvas.bind_all(
            "<MouseWheel>",
            lambda event: self.column_canvas.yview_scroll(
                int(-1 * (event.delta / 120)), "units"
            ),
        )

        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=(12, 0))
        ttk.Label(actions, textvariable=self.status_text).pack(side="left")
        self.next_button = ttk.Button(
            actions,
            text="Next",
            command=self._continue,
            state="disabled",
        )
        self.next_button.pack(side="right")

    def _browse_csv(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select CSV file",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if selected:
            self.csv_path.set(selected)
            self._load_csv()

    def _load_csv(self) -> None:
        path = self.csv_path.get().strip()
        if not path:
            messagebox.showerror("CSV required", "Choose a CSV file first.")
            return
        try:
            dataframe = dojo.preview_dataset(path)
        except Exception as error:
            messagebox.showerror("Could not load CSV", str(error))
            return

        self.dataframe = dataframe
        self.input_vars.clear()
        self.target_vars.clear()
        for child in self.column_rows.winfo_children():
            child.destroy()

        for column in dataframe.columns:
            input_var = BooleanVar(master=self, value=False)
            target_var = BooleanVar(master=self, value=False)
            self.input_vars[column] = input_var
            self.target_vars[column] = target_var
            row = ttk.Frame(self.column_rows)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=str(column), width=42).pack(side="left", anchor="w")
            ttk.Checkbutton(row, variable=input_var).pack(side="left", padx=(4, 60))
            target_checkbox = ttk.Checkbutton(row, variable=target_var)
            target_checkbox.pack(side="left")
            if not is_numeric_dtype(dataframe[column]):
                target_checkbox.state(["disabled"])

        self.data_summary.configure(
            text=(
                "{} cleaned rows | {} columns | missing and duplicate rows removed"
            ).format(len(dataframe), len(dataframe.columns))
        )
        self.status_text.set("Choose at least one input and one numeric target.")
        self.next_button.configure(state="normal")

    def _continue(self) -> None:
        input_columns = self.selected_columns(self.input_vars)
        target_columns = self.selected_columns(self.target_vars)
        if not input_columns:
            messagebox.showerror("Inputs required", "Select at least one input.")
            return
        if not target_columns:
            messagebox.showerror(
                "Targets required", "Select at least one numeric target."
            )
            return
        overlap = set(input_columns) & set(target_columns)
        if overlap:
            messagebox.showerror(
                "Invalid selection",
                "A column cannot be both an input and a target: "
                + ", ".join(sorted(overlap)),
            )
            return
        self.on_next()

    def get_selection(self) -> Tuple[str, List[str], List[str]]:
        csv_path = self.csv_path.get().strip()
        if not csv_path or self.dataframe.empty:
            raise ValueError("Load a CSV before starting training.")
        return (
            csv_path,
            self.selected_columns(self.input_vars),
            self.selected_columns(self.target_vars),
        )

    @staticmethod
    def selected_columns(variables: Dict[str, BooleanVar]) -> List[str]:
        return [column for column, variable in variables.items() if variable.get()]
