"""Run one merge in its own process: ``python -m musubi_tuner_gui.model_merge.worker --recipe <json> [--check]``.

The recipe JSON holds ``items`` (kind, path, weight, enabled) and ``options`` (``engine.MergeOptions`` fields). The
worker prints one JSON object per line on stdout: ``{"event": "plan", "report": ...}``, throttled ``progress``
events, and finally ``done`` or ``error``. A file named ``<recipe>.stop`` asks it to stop between tensors (the
partial output is removed). ``--check`` only plans (reads headers) and reports.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback


def _emit(event: str, **data) -> None:
    sys.stdout.write(json.dumps({"event": event, **data}, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def load_recipe(path: str):
    from .engine import MergeItem, MergeOptions

    with open(path, "r", encoding="utf-8") as handle:
        recipe = json.load(handle)
    items = [MergeItem(**{k: v for k, v in item.items() if k in ("kind", "path", "weight", "enabled")}) for item in recipe.get("items", [])]
    fields = MergeOptions.__dataclass_fields__
    options = MergeOptions(**{k: v for k, v in recipe.get("options", {}).items() if k in fields})
    return items, options


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SECourses Musubi Trainer model / LoRA merge worker")
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--check", action="store_true", help="only check the merge and print the plan")
    args = parser.parse_args(argv)

    from .engine import MergeError, MergeStopped, plan, run

    stop = threading.Event()
    stop_file = args.recipe + ".stop"

    def watch_stop():
        while not stop.is_set():
            if os.path.exists(stop_file):
                stop.set()
                return
            time.sleep(0.3)

    threading.Thread(target=watch_stop, daemon=True).start()
    try:
        items, options = load_recipe(args.recipe)
        merge_plan = plan(items, options)
    except MergeError as error:
        _emit("error", message=str(error))
        return 2
    except Exception as error:  # an unexpected failure: the message plus the trace for the log
        _emit("error", message=f"{type(error).__name__}: {error}", trace=traceback.format_exc())
        return 1
    _emit("plan", report=merge_plan.report(), output=merge_plan.options.output_path, bytes=merge_plan.output_bytes,
          kind=merge_plan.output_kind, units=len(merge_plan.units) or len(merge_plan.lora_groups))
    if args.check:
        merge_plan.close()
        _emit("done", checked=True)
        return 0

    last = [0.0]

    def progress(state):
        now = time.time()
        if now - last[0] >= 0.5 or state.stage in ("done", "starting"):
            last[0] = now
            _emit("progress", **state.as_dict())

    try:
        summary = run(merge_plan, progress=progress, stop=stop)
    except MergeStopped:
        merge_plan.close()
        _emit("stopped")
        return 3
    except MergeError as error:
        merge_plan.close()
        _emit("error", message=str(error))
        return 2
    except Exception as error:
        merge_plan.close()
        _emit("error", message=f"{type(error).__name__}: {error}", trace=traceback.format_exc())
        return 1
    finally:
        stop.set()
    _emit("done", **summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
