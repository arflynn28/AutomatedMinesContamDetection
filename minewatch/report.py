"""Text report and phone notification for a Sentinel-2 run."""

import os
from datetime import datetime

from minewatch import config
from minewatch.flags import describe


def write_report(report_dir, days_done, new_obs, flags):
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    lines = [f"Sentinel-2 site report {stamp}",
             f"Days processed: {', '.join(days_done) if days_done else 'none'}",
             f"Site observations: {len(new_obs)}"]
    if not new_obs.empty:
        good = (new_obs["n_valid"] >= config.MIN_VALID_PX).sum()
        lines.append(f"Observations with >= {config.MIN_VALID_PX} cloud-free pixels: {good}")
    if flags.empty:
        lines.append("Flags: 0")
    else:
        lines.append(f"Flags: {len(flags)}")
        for kind, grp in flags.groupby("flag"):
            lines.append(f"\n{kind}: {len(grp)}")
            top = grp.sort_values("value", ascending=(kind == "vegetation_loss")).head(20)
            for r in top.itertuples():
                label = "expected" if kind == "vegetation_loss" else "reference p99"
                lines.append(f"  {r.date}  {r.site_id}  {describe(r)}  "
                             f"value {r.value} ({label} {r.baseline})")
        # Sites flagged on two or more dates are less likely to be one-scene artefacts.
        n_days = flags.groupby(["flag", "site_id"])["date"].nunique()
        persistent = n_days[n_days >= 2].reset_index(name="days")
        lines.append(f"\nPersistent (flagged on >= 2 dates): {len(persistent)}")
        first = flags.drop_duplicates(["flag", "site_id"]).set_index(["flag", "site_id"])
        for r in persistent.sort_values("days", ascending=False).head(20).itertuples():
            info = first.loc[(r.flag, r.site_id)]
            lines.append(f"  {r.flag}  {r.site_id}  {describe(info)}  dates {r.days}  "
                         f"({info.get('lat')}, {info.get('lon')})")
    text = "\n".join(lines)
    path = report_dir / f"s2_report_{stamp}.txt"
    path.write_text(text)
    if not flags.empty:
        flags.to_csv(report_dir / f"s2_flags_{stamp}.csv", index=False)
    return text, path


def notify(text):
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        return
    import requests
    try:
        requests.post(f"https://ntfy.sh/{topic}", data=text[:3500].encode("utf-8"),
                      headers={"Title": "Minewatch Sentinel-2 report"}, timeout=30)
    except Exception as exc:  # noqa: BLE001
        print(f"ntfy failed: {exc}")
