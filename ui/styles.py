"""Shared Tkinter theme and widget styles."""

from tkinter import Tk, ttk


def configure_styles(root: Tk) -> None:
    background = "#F3F6FB"
    foreground = "#243247"
    accent = "#3468D4"
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    root.configure(background=background)
    style.configure(".", font=("Segoe UI", 10))
    style.configure("TFrame", background=background)
    style.configure("TLabel", background=background, foreground=foreground)
    style.configure(
        "PageTitle.TLabel",
        font=("Segoe UI", 20, "bold"),
        foreground="#17263D",
    )
    style.configure(
        "Subtitle.TLabel", font=("Segoe UI", 10), foreground="#64748B"
    )
    style.configure(
        "Section.TLabel",
        font=("Segoe UI", 11, "bold"),
        foreground="#334155",
    )
    style.configure(
        "TLabelframe",
        background=background,
        bordercolor="#D9E1EC",
        relief="solid",
    )
    style.configure(
        "TLabelframe.Label",
        background=background,
        foreground=foreground,
        font=("Segoe UI", 10, "bold"),
    )
    style.configure(
        "TNotebook",
        background=background,
        borderwidth=0,
        tabmargins=(4, 6, 4, 0),
    )
    style.configure(
        "TNotebook.Tab",
        padding=(18, 10),
        background="#E7ECF4",
        foreground="#526176",
        font=("Segoe UI", 10, "bold"),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", "#FFFFFF"), ("active", "#DDE6F3")],
        foreground=[("selected", accent), ("active", foreground)],
    )
    style.configure(
        "TButton",
        padding=(12, 8),
        background="#E5EAF2",
        foreground=foreground,
        borderwidth=0,
        focusthickness=0,
    )
    style.map(
        "TButton",
        background=[("pressed", "#D2DCEB"), ("active", "#DCE5F1")],
    )
    style.configure(
        "Accent.TButton",
        padding=(14, 8),
        background=accent,
        foreground="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
    )
    style.map(
        "Accent.TButton",
        background=[
            ("disabled", "#A9BADA"),
            ("pressed", "#244FAE"),
            ("active", "#2B5CC1"),
        ],
        foreground=[("disabled", "#F2F5FA"), ("!disabled", "#FFFFFF")],
    )
    style.configure(
        "TEntry",
        padding=7,
        fieldbackground="#FFFFFF",
        bordercolor="#CBD5E1",
        lightcolor="#CBD5E1",
        darkcolor="#CBD5E1",
    )
    style.configure("TCheckbutton", background=background, foreground=foreground)
    style.map(
        "TCheckbutton",
        background=[("active", background)],
        foreground=[("disabled", "#94A3B8")],
    )
    style.configure(
        "TProgressbar",
        troughcolor="#E2E8F0",
        background=accent,
        bordercolor="#E2E8F0",
        lightcolor=accent,
        darkcolor=accent,
    )
