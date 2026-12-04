"""Small themed widgets for the Studio: tooltip, status chip, check card,
section header and a dark message dialog."""
from __future__ import annotations

import tkinter as tk
from typing import Callable, List, Optional, Sequence

import customtkinter as ctk

from . import theme as T


def font(size: int = 12, weight: str = "normal", family: Optional[str] = None) -> ctk.CTkFont:
    return ctk.CTkFont(family=family or T.FONT_FAMILY, size=size, weight=weight)


def safe_bind(widget, seq: str, fn) -> None:
    """bind() that also works for widgets that refuse it (CTkSegmentedButton): binds the children."""
    try:
        widget.bind(seq, fn, add="+")
    except NotImplementedError:
        for ch in widget.winfo_children():
            safe_bind(ch, seq, fn)


class Tooltip:
    """Hover tooltip (shown after a short delay) for any tk/ctk widget."""

    def __init__(self, widget, text_fn, delay_ms: int = 450, wrap: int = 340):
        self.widget = widget
        self.text_fn = text_fn if callable(text_fn) else (lambda: text_fn)
        self.delay = delay_ms
        self.wrap = wrap
        self.tip: Optional[tk.Toplevel] = None
        self._after = None
        safe_bind(widget, "<Enter>", self._schedule)
        safe_bind(widget, "<Leave>", self._hide)
        safe_bind(widget, "<ButtonPress>", self._hide)

    def _schedule(self, _e=None):
        self._cancel()
        self._after = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self._after is not None:
            try:
                self.widget.after_cancel(self._after)
            except Exception:
                pass
            self._after = None

    def _show(self):
        text = self.text_fn()
        if not text:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.attributes("-topmost", True)
        tw.configure(bg=T.GOLD_DARK)
        scale = ctk.ScalingTracker.get_widget_scaling(self.widget)
        lbl = tk.Label(tw, text=text, justify="left", bg=T.CARD_HI, fg=T.TEXT, padx=int(8 * scale),
                       pady=int(5 * scale), wraplength=int(self.wrap * scale), font=(T.FONT_FAMILY, 9))
        lbl.pack(padx=1, pady=1)
        tw.update_idletasks()
        sw = self.widget.winfo_screenwidth()
        if x + tw.winfo_width() > sw - 8:
            x = sw - tw.winfo_width() - 8
        tw.wm_geometry(f"+{x}+{y}")

    def _hide(self, _e=None):
        self._cancel()
        if self.tip is not None:
            try:
                self.tip.destroy()
            except Exception:
                pass
            self.tip = None


class Chip(ctk.CTkLabel):
    """Rounded status pill: PASS / WARN / FAIL / INFO / STALE."""

    def __init__(self, master, status: str = "pending", **kw):
        super().__init__(master, text="", corner_radius=9, height=20, width=50, font=font(10, "bold"), **kw)
        self.set(status)

    def set(self, status: str, text: Optional[str] = None):
        fg, bg, label = T.STATUS.get(status, T.STATUS["info"])
        self.configure(text=text or label, text_color=fg, fg_color=bg)


class CheckCard(ctk.CTkFrame):
    """A report card: coloured side strip, title + chip, big value, detail line."""

    def __init__(self, master, title: str, **kw):
        super().__init__(master, fg_color=T.CARD, corner_radius=8, border_width=0, **kw)
        self.grid_columnconfigure(1, weight=1)
        self.strip = ctk.CTkFrame(self, width=4, height=8, corner_radius=2, fg_color=T.STALE)
        self.strip.grid(row=0, column=0, rowspan=3, sticky="ns", padx=(5, 0), pady=7)
        self.title = ctk.CTkLabel(self, text=title, font=font(11), text_color=T.TEXT_MUTED, anchor="w", height=16)
        self.title.grid(row=0, column=1, sticky="w", padx=(8, 4), pady=(5, 0))
        self.chip = Chip(self)
        self.chip.grid(row=0, column=2, sticky="e", padx=(0, 7), pady=(5, 0))
        self.value = ctk.CTkLabel(self, text="—", font=font(16, "bold"), text_color=T.TEXT, anchor="w", height=22)
        self.value.grid(row=1, column=1, columnspan=2, sticky="w", padx=(8, 6))
        self.detail = ctk.CTkLabel(self, text="", font=font(10), text_color=T.TEXT_DIM, anchor="w", height=14,
                                   justify="left", wraplength=150)
        self.detail.grid(row=2, column=1, columnspan=2, sticky="w", padx=(8, 6), pady=(0, 6))
        self._rule = ""
        self._full_detail = ""
        def tip():
            return (self.title.cget("text") + ": " + self.value.cget("text") + "\n" + self._full_detail
                    + ("\nRule: " + self._rule if self._rule else "")).strip()
        for w in (self.title, self.value, self.detail, self.chip):
            Tooltip(w, tip)
        self.bind("<Configure>", self._wrap, add="+")

    def _wrap(self, _e=None):
        w = self.winfo_width()
        scale = ctk.ScalingTracker.get_widget_scaling(self)
        if w > 40:
            self.detail.configure(wraplength=max(60, int(w / scale) - 24))

    def update_check(self, c) -> None:
        fg, _, _ = T.STATUS.get(c.status, T.STATUS["info"])
        self.title.configure(text=c.title)
        self.strip.configure(fg_color=fg)
        self.chip.set(c.status)
        vcol = T.TEXT if c.status not in ("stale", "pending") else T.TEXT_DIM
        self.value.configure(text=c.value, text_color=vcol)
        self.detail.configure(text=c.detail)
        self._full_detail = c.detail
        self._rule = c.rule


class SectionHeader(ctk.CTkFrame):
    def __init__(self, master, title: str, note: str = "", **kw):
        super().__init__(master, fg_color="transparent", **kw)
        self.grid_columnconfigure(1, weight=1)
        ctk.CTkFrame(self, width=3, height=16, corner_radius=1, fg_color=T.GOLD).grid(row=0, column=0, padx=(0, 7),
                                                                                    sticky="w")
        ctk.CTkLabel(self, text=title.upper(), font=font(11, "bold"), text_color=T.GOLD, anchor="w",
                     height=18).grid(row=0, column=1, sticky="w")
        if note:
            ctk.CTkLabel(self, text=note, font=font(10), text_color=T.TEXT_DIM, anchor="w", justify="left",
                         wraplength=400, height=14).grid(row=1, column=0, columnspan=2, sticky="w", pady=(1, 0))


class MessageDialog(ctk.CTkToplevel):
    """Dark modal-ish message box with an accent strip. ``auto_close_ms`` for smoke runs."""

    def __init__(self, master, title: str, message: str, kind: str = "info", details: str = "",
                 buttons: Sequence[str] = ("OK",), on_close: Optional[Callable[[str], None]] = None,
                 auto_close_ms: Optional[int] = None, width: int = 520):
        super().__init__(master, fg_color=T.PANEL)
        self.title(title)
        self.resizable(False, False)
        self.result = None
        self._on_close = on_close
        col = {"info": T.INFO, "ok": T.OK, "warn": T.WARN, "error": T.FAIL}.get(kind, T.INFO)
        self.grid_columnconfigure(1, weight=1)
        ctk.CTkFrame(self, width=5, corner_radius=0, fg_color=col).grid(row=0, column=0, rowspan=4, sticky="ns")
        ctk.CTkLabel(self, text=title, font=font(15, "bold"), text_color=T.TEXT, anchor="w").grid(
            row=0, column=1, sticky="w", padx=18, pady=(16, 4))
        ctk.CTkLabel(self, text=message, font=font(12), text_color=T.TEXT, anchor="w", justify="left",
                     wraplength=width - 50).grid(row=1, column=1, sticky="w", padx=18, pady=(0, 8))
        r = 2
        if details:
            tb = ctk.CTkTextbox(self, width=width - 40, height=min(220, 18 * (details.count("\n") + 2)),
                                font=ctk.CTkFont(family=T.MONO, size=11), fg_color=T.BG, text_color=T.TEXT_MUTED,
                                wrap="word")
            tb.insert("1.0", details)
            tb.configure(state="disabled")
            tb.grid(row=r, column=1, sticky="ew", padx=18, pady=(0, 10))
            r += 1
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=r, column=1, sticky="e", padx=18, pady=(4, 16))
        for k, b in enumerate(buttons):
            primary = k == 0
            ctk.CTkButton(bar, text=b, width=96, height=30, font=font(12, "bold" if primary else "normal"),
                          fg_color=T.GOLD if primary else T.CARD_HI, hover_color=T.GOLD_HI if primary else T.NAVY_HI,
                          text_color="#16120A" if primary else T.TEXT,
                          command=lambda b=b: self._close(b)).pack(side="left", padx=(8, 0))
        self.protocol("WM_DELETE_WINDOW", lambda: self._close(None))
        self.transient(master)
        ico = getattr(master, "_ico", None)
        if ico:
            self.after(250, lambda: self._set_icon(ico))     # after CTkToplevel sets its default icon
        self.after(30, self._center)
        if auto_close_ms:
            self.after(auto_close_ms, lambda: self._close(buttons[0] if buttons else None))

    def _set_icon(self, ico):
        try:
            self.iconbitmap(ico)
        except Exception:
            pass

    def _center(self):
        try:
            self.update_idletasks()
            m = self.master
            x = m.winfo_rootx() + (m.winfo_width() - self.winfo_width()) // 2
            y = m.winfo_rooty() + (m.winfo_height() - self.winfo_height()) // 3
            self.geometry(f"+{max(0, x)}+{max(0, y)}")
            self.lift()
            self.focus_force()
        except Exception:
            pass

    def _close(self, result):
        self.result = result
        try:
            self.destroy()
        except Exception:
            pass
        if self._on_close:
            self._on_close(result)
