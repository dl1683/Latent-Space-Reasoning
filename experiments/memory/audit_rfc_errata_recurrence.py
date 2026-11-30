"""Public RFC errata development probe; not a learned or held experiment."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from dateutil import __version__, tz
from dateutil.rrule import DAILY, rrule, rrulestr


def main():
    utc = timezone.utc
    zone = "America/New_York"
    counts = Counter()
    for y in range(2007, 2027):
        d = datetime(y, 3, 8)
        d += timedelta(days=(6 - d.weekday()) % 7)
        for h in (1, 2, 3):
            wall = d.replace(hour=h, minute=30)
            prev = wall - timedelta(days=1)
            after = wall + timedelta(days=1)
            z = ZoneInfo(zone)
            assert prev.replace(tzinfo=z).utcoffset() == timedelta(hours=-5)
            assert after.replace(tzinfo=z).utcoffset() == timedelta(hours=-4)
            gap = h == 2
            assert tz.datetime_exists(wall, tz.gettz(zone)) != gap
            offset = timedelta(hours=-5 if h <= 2 else -4)
            expected = (wall - offset).replace(tzinfo=utc)
            for name, info in [("zoneinfo", z), ("dateutil", tz.gettz(zone))]:
                seq = list(rrule(DAILY, dtstart=prev.replace(tzinfo=info), count=3))
                assert len(seq) == 3 and seq[1].replace(tzinfo=None) == wall
                actual = seq[1].astimezone(utc)
                counts[name, "gap" if gap else "ordinary", actual == expected] += 1
                if gap:
                    assert seq[2].replace(tzinfo=None) == after
        for mode in ("floating", "UTC"):
            start = datetime(y, 1, 1, 9, tzinfo=None if mode == "floating" else utc)
            suffix = "" if mode == "floating" else "Z"
            got = list(rrulestr(f"FREQ=DAILY;UNTIL={y}0103T090000{suffix}", dtstart=start))
            assert got == [start + timedelta(days=i) for i in range(3)]
            counts["until", mode, True] += 1
            try:
                list(rrulestr(f"FREQ=DAILY;UNTIL={y}0103T090000" + ("Z" if not suffix else ""), dtstart=start))
            except ValueError:
                counts["until_mismatch", mode, True] += 1
            else:
                counts["until_mismatch", mode, False] += 1
    print(__version__)
    for k, v in sorted(counts.items()):
        print(k, v)
    if __version__ == "2.9.0.post0":
        dateutil_gap_expected = False
    elif __version__ in {"3.0.0", "4.0.0"}:
        dateutil_gap_expected = True
    else:
        raise RuntimeError(
            "Unreviewed python-dateutil version; add a pinned gap-time expectation"
        )
    expected = {
        ("zoneinfo", "gap", True): 20,
        ("dateutil", "gap", dateutil_gap_expected): 20,
        ("zoneinfo", "ordinary", True): 40,
        ("dateutil", "ordinary", True): 40,
        ("until", "floating", True): 20,
        ("until", "UTC", True): 20,
        ("until_mismatch", "floating", True): 20,
        ("until_mismatch", "UTC", True): 20,
    }
    assert counts == expected, counts


if __name__ == "__main__":
    main()
