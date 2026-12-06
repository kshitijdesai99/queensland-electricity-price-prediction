"""Download the original AEMO reports used in the Queensland notebook."""

import argparse
import csv
import json
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile, is_zipfile


NEMWEB = "https://nemweb.com.au"
RAW_DIR = Path(__file__).resolve().parent / "data" / "raw" / "aemo"
MANIFEST = RAW_DIR / "manifest.json"
SUMMARY = RAW_DIR / "summary.json"
PENDING = MANIFEST.with_suffix(".pending.json")
MONTHLY_TABLES = ("DISPATCHPRICE", "DISPATCHREGIONSUM", "P5MIN_REGIONSOLUTION")
REPORTS = {"DispatchIS_Reports": "DISPATCHIS", "P5_Reports": "P5MIN"}
TABLE_NAMES = {
    (b"DISPATCH", b"PRICE"): "DISPATCHPRICE",
    (b"DISPATCH", b"REGIONSUM"): "DISPATCHREGIONSUM",
    (b"P5MIN", b"REGIONSOLUTION"): "P5MIN_REGIONSOLUTION",
}


def listing(directory):
    with urlopen(NEMWEB + directory, timeout=45) as response:
        contents = response.read().decode()
    return [
        (int(size), urljoin(NEMWEB, href))
        for size, href in re.findall(r'(\d+)\s+<A HREF="([^"]+\.zip)"', contents, re.I)
    ]


def filename(url):
    return unquote(urlsplit(url).path.rsplit("/", 1)[-1])


def archive_entry(source, size, url):
    return {
        "source": source,
        "bytes": size,
        "url": url,
        "path": f"{source}/{filename(url)}",
    }


def monthly_entries(month):
    root = (
        "/Data_Archive/Wholesale_Electricity/MMSDM/"
        f"{month[:4]}/MMSDM_{month[:4]}_{month[4:]}/MMSDM_Historical_Data_SQLLoader"
    )
    dispatch = listing(root + "/DATA/")
    predispatch = listing(root + "/P5MIN_ALL_DATA/")
    entries = []
    for table in MONTHLY_TABLES:
        candidates = predispatch if table == "P5MIN_REGIONSOLUTION" else dispatch
        pattern = rf"^PUBLIC_(?:DVD_{table}(?:_ALL)?_|ARCHIVE#{table}#(?:ALL#)?FILE\d+#){month}010000\.zip$"
        matches = [(size, url) for size, url in candidates if re.fullmatch(pattern, filename(url), re.I)]
        if not matches:
            raise RuntimeError(f"AEMO listing has no {table} archive for {month}")
        entries.extend(archive_entry(table, size, url) for size, url in matches)
    return entries


def recent_entries(folder, report):
    archive = listing(f"/Reports/Archive/{folder}/")
    current = listing(f"/Reports/Current/{folder}/")
    daily_pattern = rf"PUBLIC_{report}_(202611\d{{2}}|2026120[1-6])\.zip"
    daily = [(size, url) for size, url in archive if re.fullmatch(daily_pattern, filename(url), re.I)]
    daily_dates = {filename(url).split("_")[-1][:8] for _, url in daily}
    expected = {f"202611{day:02}" for day in range(1, 31)}
    if missing := expected - daily_dates:
        raise RuntimeError(f"Missing {report} daily archives: {', '.join(sorted(missing))}")
    # An AEMO daily ZIP labelled D ends with the midnight interval ending on D+1.
    last_day = datetime.strptime(max(daily_dates), "%Y%m%d")
    current_boundary = (last_day + timedelta(days=1)).strftime("%Y%m%d") + "0000"
    current_pattern = rf"PUBLIC_{report}_(2026120[1-6])([0-9]{{4}})_\d+\.zip"
    latest = []
    for size, url in current:
        match = re.fullmatch(current_pattern, filename(url), re.I)
        if match and match[1] + match[2] > current_boundary:
            latest.append((size, url))
    return [
        *(archive_entry(f"{report}_daily", size, url) for size, url in daily),
        *(archive_entry(f"{report}_current", size, url) for size, url in latest),
    ]


def download(entry):
    path = RAW_DIR / entry["path"]
    if path.is_file() and path.stat().st_size == entry["bytes"] and is_zipfile(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary = Path(output.name)
                request = Request(entry["url"])
                if attempt:
                    request.add_header("Range", f"bytes=0-{entry['bytes'] - 1}")
                with urlopen(request, timeout=90) as response:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
            if temporary.stat().st_size != entry["bytes"] or not is_zipfile(temporary):
                raise OSError(f"Incomplete ZIP for {entry['url']}")
            temporary.replace(path)
            return
        except (OSError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def download_snapshot(entries, workers):
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(download, entry): entry for entry in entries}
        for done, job in enumerate(as_completed(jobs), start=1):
            try:
                job.result()
            except (OSError, HTTPException) as error:
                failures.append((jobs[job]["path"], str(error)))
            if done % 50 == 0 or done == len(jobs):
                print(f"Download {done:,}/{len(jobs):,}, {len(failures)} errors", flush=True)
    if failures:
        for path, reason in failures[:10]:
            print(f"{path}: {reason}", flush=True)
        raise RuntimeError(f"{len(failures)} downloads failed. The pending snapshot can be resumed.")
    PENDING.replace(MANIFEST)


def acquire():
    months = [
        f"{year}{month:02}"
        for year in range(2021, 2027)
        for month in range(1, 13)
        if 202110 <= year * 100 + month <= 202610
    ]
    with ThreadPoolExecutor(max_workers=12) as pool:
        entries = [entry for batch in pool.map(monthly_entries, months) for entry in batch]
        for folder, report in REPORTS.items():
            entries.extend(recent_entries(folder, report))
    print(f"Found {len(entries):,} ZIPs totalling {sum(e['bytes'] for e in entries) / 1e9:.2f} GB", flush=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PENDING.write_text(json.dumps(entries, indent=2) + "\n")
    download_snapshot(entries, workers=6)


def csv_members(archive):
    for member in archive.namelist():
        if member.lower().endswith(".zip"):
            with ZipFile(BytesIO(archive.read(member))) as nested:
                yield from csv_members(nested)
        elif member.lower().endswith(".csv"):
            with archive.open(member) as file:
                yield file


def raw_rows(entry, requested_tables):
    """Stream source rows for QLD1, together with their report metadata."""
    with ZipFile(RAW_DIR / entry["path"]) as archive:
        for member in csv_members(archive):
            schemas = {}
            report_created = None
            for line in member:
                kind = line[:2]
                if entry["source"] not in MONTHLY_TABLES and line.startswith(b"C,NEMP.WORLD,"):
                    header = next(csv.reader([line.decode()]))
                    report_created = f"{header[5]} {header[6]}"
                if kind not in (b"I,", b"D,"):
                    continue
                prefix = line.split(b",", 4)
                key = tuple(prefix[1:4])
                table = TABLE_NAMES.get(key[:2])
                if table not in requested_tables:
                    continue
                if kind == b"I,":
                    columns = tuple(next(csv.reader([line.decode()]))[4:])
                    region = columns.index("REGIONID") + 4
                    target_name = "INTERVAL_DATETIME" if table.startswith("P5MIN") else "SETTLEMENTDATE"
                    target = columns.index(target_name) + 4
                    run = columns.index("RUN_DATETIME") + 4 if "RUN_DATETIME" in columns else target
                    schemas[key] = columns, region, target, run
                    continue
                columns, region, target, run = schemas[key]
                fields = prefix[4].split(b",", max(region, target, run) - 3)
                if fields[region - 4] in (b"QLD1", b'"QLD1"'):
                    yield (
                        table, columns, fields[target - 4].strip(b'"'),
                        fields[run - 4].strip(b'"'), report_created, line,
                    )


def record(columns, line, report_created):
    fields = next(csv.reader([line.decode()]))[4:]
    return dict(zip(columns, fields, strict=True)) | {"REPORT_CREATED_AT": report_created}


def profile_entry(entry):
    stats = {}
    previous_schema = {}
    forecast_targets = {}
    for table, columns, target, run, issue, line in raw_rows(entry, MONTHLY_TABLES):
        if table not in stats:
            stats[table] = {
                "rows": 0, "columns": set(), "target_min": target, "target_max": target,
                "run_min": run, "run_max": run, "issue_rows": 0, "issues": set(),
                "intervals": set(), "examples": [],
            }
        counts = stats[table]
        counts["rows"] += 1
        if previous_schema.get(table) is not columns:
            counts["columns"].update(columns)
            previous_schema[table] = columns
        counts["target_min"] = min(counts["target_min"], target)
        counts["target_max"] = max(counts["target_max"], target)
        counts["run_min"] = min(counts["run_min"], run)
        counts["run_max"] = max(counts["run_max"], run)
        if issue:
            counts["issue_rows"] += 1
            counts["issues"].add(issue)
            if table == "P5MIN_REGIONSOLUTION":
                forecast_targets.setdefault((issue, run), set()).add(target)
        counts["intervals"].add(run)
        if len(counts["examples"]) < 12:
            counts["examples"].append(record(columns, line, issue))
    if "P5MIN_REGIONSOLUTION" in stats:
        forecast = stats["P5MIN_REGIONSOLUTION"]
        forecast["reported_runs"] = len(forecast_targets)
        forecast["complete_reported_runs"] = 0
        for (_, run), targets in forecast_targets.items():
            first = datetime.strptime(run.decode(), "%Y/%m/%d %H:%M:%S")
            expected = {
                (first + timedelta(minutes=5 * step)).strftime("%Y/%m/%d %H:%M:%S").encode()
                for step in range(12)
            }
            forecast["complete_reported_runs"] += targets == expected
    return stats


def summarise():
    entries = json.loads(MANIFEST.read_text())
    result = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for done, batch in enumerate(pool.map(profile_entry, entries, chunksize=4), start=1):
            for table, counts in batch.items():
                if table not in result:
                    result[table] = counts | {
                        "monthly_examples": counts["examples"], "recent_examples": [],
                    }
                else:
                    total = result[table]
                    for key in ("rows", "issue_rows", "reported_runs", "complete_reported_runs"):
                        if key in counts:
                            total[key] += counts[key]
                    for key in ("columns", "issues", "intervals"):
                        total[key].update(counts[key])
                    for key in ("target", "run"):
                        total[f"{key}_min"] = min(total[f"{key}_min"], counts[f"{key}_min"])
                        total[f"{key}_max"] = max(total[f"{key}_max"], counts[f"{key}_max"])
                if counts["issues"]:
                    result[table]["recent_examples"] = counts["examples"]
            if done % 50 == 0 or done == len(entries):
                print(f"Inspected {done:,}/{len(entries):,} ZIPs", flush=True)

    price = result["DISPATCHPRICE"]
    demand = result["DISPATCHREGIONSUM"]
    price["latest_shared_actual"] = max(price["intervals"] & demand["intervals"]).decode()
    for counts in result.values():
        counts.pop("examples")
        counts["columns"] = sorted(counts["columns"])
        issues = counts.pop("issues")
        counts["first_report_created"] = min(issues) if issues else None
        counts["last_report_created"] = max(issues) if issues else None
        for field in ("target_min", "target_max", "run_min", "run_max"):
            counts[field] = counts[field].decode()
        intervals = counts.pop("intervals")
        cursor = datetime.strptime(counts["run_min"], "%Y/%m/%d %H:%M:%S")
        end = datetime.strptime(counts["run_max"], "%Y/%m/%d %H:%M:%S")
        missing = []
        while cursor <= end:
            label = cursor.strftime("%Y/%m/%d %H:%M:%S")
            if label.encode() not in intervals:
                missing.append(label)
            cursor += timedelta(minutes=5)
        counts["missing_intervals"] = missing
        counts["missing_recent_intervals"] = [label for label in missing if label >= "2026/11/01"]
    temporary = SUMMARY.with_suffix(".pending.json")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(SUMMARY)


@dataclass(frozen=True)
class RawDataset:
    name: str
    entries: tuple
    summary: dict

    @property
    def columns(self):
        return (*self.summary["columns"], "REPORT_CREATED_AT")

    @property
    def shape(self):
        return self.summary["rows"], len(self.columns)

    def rows(self):
        """Iterate the original fields and report creation time without materialising the table."""
        for entry in self.entries:
            for _, columns, _, _, issue, line in raw_rows(entry, (self.name,)):
                yield record(columns, line, issue)


def load_raw():
    entries = json.loads(MANIFEST.read_text())
    overview = json.loads(SUMMARY.read_text())
    datasets = []
    for table in MONTHLY_TABLES:
        report = "P5MIN" if table.startswith("P5MIN") else "DISPATCHIS"
        sources = {table, f"{report}_daily", f"{report}_current"}
        files = tuple(entry for entry in entries if entry["source"] in sources)
        datasets.append(RawDataset(table, files, overview[table]))
    return tuple(datasets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("download", "resume", "summarise"), default="download", nargs="?")
    step = parser.parse_args().step
    if step == "download":
        acquire()
    elif step == "resume":
        download_snapshot(json.loads(PENDING.read_text()), workers=4)
    else:
        summarise()
