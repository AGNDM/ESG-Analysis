#!/usr/bin/env python3
"""Download every unique link in the sample-selection PDF and linked PDFs."""

from __future__ import annotations

import csv
import concurrent.futures
import hashlib
import html.parser
import json
import mimetypes
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse


PDF = Path("在沪日企esg_企业样本选择_1 - シート1.pdf")
OUT = Path("sheet_link_downloads")

LABELS = {
    "sww.sh.gov.cn": "00_上海市商务委员会",
    "panasonic.cn": "01_松下",
    "hitachi.com.cn": "02_日立中国",
    "hitachi.com": "03_日立全球",
    "mitsubishielectric.com.cn": "04_三菱电机中国",
    "mitsubishielectric.co.jp": "05_三菱电机全球",
    "fanuc.co.jp": "06_发那科",
    "yaskawa.co.jp": "07_安川电机",
    "honda.com.cn": "08_本田中国",
    "global.honda": "09_本田全球",
    "nissan.com.cn": "10_日产中国",
    "saicmotor.com": "11_上汽集团",
    "catl.com": "12_宁德时代",
    "inovance.com": "13_汇川技术",
    "static.cninfo.com.cn": "14_新时达",
    "sewpg.com": "15_上海电气",
    "bydglobal.com": "16_比亚迪",
}


class LinkParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() not in {"a", "iframe", "embed", "object"}:
            return
        for key, value in attrs:
            if key.lower() in {"href", "src", "data"} and value:
                self.links.append(value.strip())


def safe_name(url: str, default: str) -> str:
    path = unquote(urlparse(url).path)
    name = Path(path).name or default
    name = re.sub(r"[^\w.()\-\u4e00-\u9fff]+", "_", name, flags=re.UNICODE)
    return name[:180] or default


def unique_path(folder: Path, name: str, url: str) -> Path:
    candidate = folder / name
    if not candidate.exists():
        return candidate
    digest = hashlib.sha256(url.encode()).hexdigest()[:10]
    return candidate.with_name(f"{candidate.stem}_{digest}{candidate.suffix}")


def pdf_urls_from_input() -> list[str]:
    proc = subprocess.run(
        ["pdfinfo", "-url", str(PDF)], check=True, text=True, capture_output=True
    )
    urls = []
    for line in proc.stdout.splitlines():
        match = re.search(r"https?://\S+", line)
        if match:
            urls.append(match.group(0))
    return sorted(set(urls))


def valid_existing(target: Path) -> bool:
    if not target.is_file() or target.stat().st_size < 100:
        return False
    if target.suffix.lower() == ".pdf":
        return subprocess.run(
            ["pdfinfo", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ).returncode == 0
    return True


def fetch(url: str, target: Path) -> tuple[bool, str, str, str]:
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid_existing(target):
        guessed = mimetypes.guess_type(target.name)[0] or ""
        return True, "200", guessed, url
    partial = target.with_name(target.name + ".part")
    resume_args = ["--continue-at", "-"] if partial.exists() and partial.stat().st_size else []
    marker = "__CURL_META__"
    proc = subprocess.run(
        [
            "curl", "--fail-with-body", "--location", "--retry", "0",
            "--connect-timeout", "15", "--max-time", "180",
            "--user-agent", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
            *resume_args,
            "--output", str(partial),
            "--write-out", f"{marker}%{{http_code}}\t%{{content_type}}\t%{{url_effective}}",
            url,
        ],
        text=True,
        capture_output=True,
    )
    meta = proc.stdout.split(marker)[-1].strip().split("\t", 2)
    status, content_type, effective = (meta + ["", "", ""])[:3]
    if proc.returncode != 0:
        return False, status, content_type, proc.stderr.strip()
    os.replace(partial, target)
    return True, status, content_type, effective


def looks_like_pdf(url: str, content_type: str = "") -> bool:
    return urlparse(url).path.lower().endswith(".pdf") or "pdf" in content_type.lower()


def main() -> int:
    OUT.mkdir(exist_ok=True)
    rows: list[dict[str, str]] = []
    urls = pdf_urls_from_input()
    (OUT / "source_urls.txt").write_text("\n".join(urls) + "\n", encoding="utf-8")

    entry_tasks = []
    for source_url in urls:
        host = urlparse(source_url).netloc.lower().removeprefix("www.")
        folder = OUT / LABELS.get(host, re.sub(r"\W+", "_", host))
        direct_pdf = looks_like_pdf(source_url)
        entry_name = safe_name(source_url, "index.pdf" if direct_pdf else "source.html")
        if not direct_pdf and not Path(entry_name).suffix:
            entry_name += ".html"
        entry = folder / entry_name
        entry_tasks.append((source_url, folder, entry))

    fetched_entries = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        future_map = {
            pool.submit(fetch, source_url, entry): (source_url, folder, entry)
            for source_url, folder, entry in entry_tasks
        }
        for future in concurrent.futures.as_completed(future_map):
            source_url, folder, entry = future_map[future]
            ok, status, content_type, detail = future.result()
            fetched_entries.append((source_url, folder, entry, ok, status, content_type, detail))

    file_tasks = []
    for source_url, folder, entry, ok, status, content_type, detail in fetched_entries:
        row = {
            "source_url": source_url,
            "download_url": source_url,
            "local_file": str(entry) if ok else "",
            "http_status": status,
            "content_type": content_type,
            "result": "downloaded" if ok else "failed",
            "detail": detail,
        }
        rows.append(row)
        if not ok:
            continue

        actual_pdf = looks_like_pdf(source_url, content_type)
        if actual_pdf:
            if entry.suffix.lower() != ".pdf":
                renamed = entry.with_suffix(".pdf")
                entry.rename(renamed)
                row["local_file"] = str(renamed)
            continue

        try:
            raw = entry.read_bytes()
            text = raw.decode("utf-8", errors="replace")
            if text.count("�") > max(20, len(text) // 100):
                text = raw.decode("gb18030", errors="replace")
        except OSError as exc:
            row["detail"] = f"saved, parse error: {exc}"
            continue

        parser = LinkParser()
        parser.feed(text)
        discovered = set()
        for link in parser.links:
            absolute = urljoin(detail if detail.startswith("http") else source_url, link)
            if looks_like_pdf(absolute):
                discovered.add(absolute)

        for file_url in sorted(discovered):
            name = safe_name(file_url, "report.pdf")
            if not name.lower().endswith(".pdf"):
                name += ".pdf"
            target = folder / name
            file_tasks.append((source_url, file_url, target))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        future_map = {
            pool.submit(fetch, file_url, target): (source_url, file_url, target)
            for source_url, file_url, target in file_tasks
        }
        for future in concurrent.futures.as_completed(future_map):
            source_url, file_url, target = future_map[future]
            ok2, status2, ctype2, detail2 = future.result()
            rows.append({
                "source_url": source_url,
                "download_url": file_url,
                "local_file": str(target) if ok2 else "",
                "http_status": status2,
                "content_type": ctype2,
                "result": "downloaded" if ok2 else "failed",
                "detail": detail2,
            })

    fields = ["source_url", "download_url", "local_file", "http_status", "content_type", "result", "detail"]
    with (OUT / "download_manifest.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "download_manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "unique_source_urls": len(urls),
        "downloaded": sum(r["result"] == "downloaded" for r in rows),
        "failed": sum(r["result"] == "failed" for r in rows),
        "pdfs": sum(r["local_file"].lower().endswith(".pdf") for r in rows),
        "output": str(OUT),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
