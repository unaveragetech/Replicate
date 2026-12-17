"""Tkinter control panel — fixed threading.

The original called asyncio.run() before root.mainloop(), freezing the
GUI forever. Here the engine runs in a worker thread; all UI updates go
through a queue drained by root.after(). Approval is a threading.Event
set by the Approve/Reject buttons. No asyncio in the GUI at all.
"""
from __future__ import annotations
import queue, threading

def run_gui(target="demo/target.py"):
    import tkinter as tk
    from tkinter import scrolledtext
    from .engine import Engine

    root = tk.Tk(); root.title("Replicate — Script Control Panel")
    root.geometry("860x620")
    q: queue.Queue = queue.Queue()
    approval = {"event": threading.Event(), "value": False}

    top = tk.Frame(root); top.pack(fill="x", padx=8, pady=6)
    tk.Label(top, text="Target:").pack(side="left")
    target_var = tk.StringVar(value=target)
    tk.Entry(top, textvariable=target_var, width=44).pack(side="left", padx=4)
    mode_var = tk.StringVar(value="full")
    tk.Radiobutton(top, text="Full Control", variable=mode_var, value="full").pack(side="left")
    tk.Radiobutton(top, text="Admin Approval", variable=mode_var, value="admin").pack(side="left")

    log = scrolledtext.ScrolledText(root, height=22)
    log.pack(fill="both", expand=True, padx=8)
    diff = scrolledtext.ScrolledText(root, height=12)
    diff.pack(fill="both", expand=True, padx=8, pady=6)

    btns = tk.Frame(root); btns.pack(fill="x", padx=8, pady=6)
    run_btn = tk.Button(btns, text="Run loop")
    approve_btn = tk.Button(btns, text="Approve change", state="disabled")
    reject_btn = tk.Button(btns, text="Reject", state="disabled")
    rollback_btn = tk.Button(btns, text="Rollback")
    for b in (run_btn, approve_btn, reject_btn, rollback_btn):
        b.pack(side="left", padx=4)

    def emit(msg): q.put(("log", str(msg)))
    def approve(it):
        q.put(("diff", it.diff)); q.put(("awaiting", it.transform))
        approval["event"].clear(); approval["event"].wait()
        return approval["value"]
    def worker():
        try:
            eng = Engine(target_var.get(), mode=mode_var.get(),
                         approve=approve, log=emit)
            applied = eng.run(rounds=5)
            emit(f"done: {len(applied)} change(s) applied")
        except Exception as ex:
            emit(f"error: {type(ex).__name__}: {ex}")
        q.put(("idle", None))
    def start():
        run_btn.config(state="disabled")
        threading.Thread(target=worker, daemon=True).start()
    def decide(value):
        approval["value"] = value; approval["event"].set()
        approve_btn.config(state="disabled"); reject_btn.config(state="disabled")
    run_btn.config(command=start)
    approve_btn.config(command=lambda: decide(True))
    reject_btn.config(command=lambda: decide(False))
    rollback_btn.config(command=lambda: emit(
        __import__("replicate.engine", fromlist=["Engine"]).Engine(target_var.get()).rollback()
        or "nothing to roll back"))

    def drain():
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "log":
                    log.insert("end", payload + "\n"); log.see("end")
                elif kind == "diff":
                    diff.delete("1.0", "end"); diff.insert("end", payload)
                elif kind == "awaiting":
                    log.insert("end", f"waiting for admin approval: {payload}\n")
                    approve_btn.config(state="normal"); reject_btn.config(state="normal")
                elif kind == "idle":
                    run_btn.config(state="normal")
        except queue.Empty:
            pass
        root.after(100, drain)
    drain()
    root.mainloop()

if __name__ == "__main__":
    run_gui()
