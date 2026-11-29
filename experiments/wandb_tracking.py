"""Read back flushed W&B records, allowing for server indexing delay."""

import time


def verify_run(wandb, path, *, base_url, summary, history=None, attempts=5):
    observed = {}
    error_type = None
    for attempt in range(attempts):
        history_ok = history is None
        try:
            # A fresh API object avoids retaining an earlier summary snapshot.
            remote = wandb.Api(overrides={"base_url": base_url}, timeout=10).run(path)
            observed = {key: remote.summary.get(key) for key in summary}
            summary_ok = all(observed[key] == value for key, value in summary.items())
            if summary_ok and history is not None:
                matches = lambda row: all(row.get(key) == value for key, value in history.items())
                try:
                    history_ok = any(matches(row) for row in remote.scan_history(keys=list(history)))
                except Exception as error:
                    error_type = type(error).__name__
                if not history_ok:
                    # Some backends expose sampled history before scan-history.
                    history_ok = any(matches(row) for row in remote.history(
                        keys=list(history), samples=500, pandas=False,
                    ))
            if summary_ok and history_ok:
                return {"path": path, "verified": True, "attempts": attempt + 1}
        except Exception as error:
            error_type = type(error).__name__
        print(f"W&B readback {attempt + 1}/{attempts}: summary={observed}, "
              f"history_verified={history_ok}, api_error={error_type}", flush=True)
        if attempt + 1 < attempts:
            time.sleep(2 ** attempt)
    raise RuntimeError(
        f"W&B upload finished but API readback is unconfirmed after {attempts} attempts: "
        f"run={path}, base_url={base_url}, expected_summary={summary}, "
        f"observed_summary={observed}, history_verified={history_ok}, api_error={error_type}. "
        "Inspect the run URL; this does not establish that upload failed."
    )
