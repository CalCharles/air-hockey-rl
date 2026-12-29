"""Audit the matched S2 replays and tabulate behavior up to the evaluation time limit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .s2_rallies import CAP, FIRST, HZ, LABELS


def collect(root):
    records = []
    chunks = {}
    manifest = json.loads((root / "inputs/manifest.json").read_text())
    for job in manifest:
        key = "{target}_{method}_{seed}".format(**job)
        parts = sorted((root / "traces").glob(f"{key}_*.npz"))
        offset = 0
        expected = None if job["method"] == "initial" else np.load(root / "inputs" / (key + ".npy"))
        for path in parts:
            with np.load(path) as data:
                assert all(data[k].item() == job[k] for k in ("target", "method", "seed"))
                length = data["length"]
                idx = np.r_[0, (length + 1).cumsum()]
                events, poses = data["events"], data["poses"]
                end = offset + len(length)
                assert data["start"] == offset and idx[-1] == len(events) == len(poses)
                assert np.all((length > 0) & (length <= CAP)) and np.isfinite(poses).all()
                hits, contacts, sent = np.add.reduceat(events, idx[:-1], axis=0).T
                assert np.all(hits >= sent) and not events[idx[:-1]].any()
                if expected is not None:
                    assert np.array_equal(np.c_[length, contacts, data["score"]], expected[offset:end])
                launch = np.arange(FIRST + offset, FIRST + end)
                # Verify the physics at reset, including both body positions, for every policy.
                match = job["target"], offset
                start = poses[idx[:-1]]
                assert np.array_equal(chunks.setdefault(match, start.copy()), start)
                records.append(
                    pd.DataFrame(
                        dict(
                            target=job["target"],
                            method=job["method"],
                            seed=job["seed"],
                            launch=launch,
                            steps=length,
                            seconds=length / HZ,
                            hits=hits,
                            sent_back=sent,
                            end=data["reason"],
                            contact_steps=contacts,
                            reward=data["score"],
                        )
                    )
                )
                offset = end
        assert offset == 1000, key
    df = pd.concat(records, ignore_index=True)
    assert not df.duplicated(["target", "method", "seed", "launch"]).any()
    assert (df.steps[df.end == "timeout"] == CAP).all()
    return df


def summaries(df, by):
    rows = []
    for key, g in df.groupby(by, sort=False):
        h, s = g.hits, g.sent_back
        end = g.end
        timeout = end == "timeout"
        bottom = end.str.contains("puck_hit_bottom")
        passed = end.str.contains("puck_passed_paddle")
        assert (bottom | passed | timeout).all()
        result = dict(zip(by, key))
        result.update(
            episodes=len(g),
            hits_mean=h.mean(),
            hits_median=h.median(),
            hits_p90=h.quantile(0.9),
            sent_back_mean=s.mean(),
            sent_back_median=s.median(),
            no_hit_pct=100 * (h == 0).mean(),
            seconds_mean=g.seconds.mean(),
            seconds_median=g.seconds.median(),
            timeouts=int(timeout.sum()),
            timeout_pct=100 * timeout.mean(),
            passed_only=int((passed & ~bottom).sum()),
            bottom_only=int((bottom & ~passed).sum()),
            both=int((bottom & passed).sum()),
            lost_on_last_step=int((~timeout & (g.steps == CAP)).sum()),
            contact_steps_mean=g.contact_steps.mean(),
        )
        for k in (1, 2, 3, 5, 10):
            result[f"hits_ge_{k}_pct"] = 100 * (h >= k).mean()
            result[f"sent_back_ge_{k}_pct"] = 100 * (s >= k).mean()
        rows.append(result)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    df = collect(root)
    print(df.end.value_counts())
    df.to_csv(root / "episodes.csv.gz", index=False)
    for name, by in [
        ("by_seed", ["method", "target", "seed"]),
        ("by_target", ["method", "target"]),
        ("metrics", ["method"]),
    ]:
        results = summaries(df, by)
        results.to_csv(root / (name + ".csv"), index=False, float_format="%.6f")
    print(results.set_index("method").loc[list(LABELS)].round(3).T.to_string())


if __name__ == "__main__":
    main()
