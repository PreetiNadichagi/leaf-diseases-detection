#!/usr/bin/env python3
"""
Download images from a CSV of URLs into data/500_images/
Usage:
  python scripts/fetch_images.py --csv path/to/urls.csv --url-column image_url --limit 500

The script will try to auto-detect a URL column if --url-column isn't provided.
It creates a manifest CSV with the results.
"""
import argparse
import csv
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except Exception:
    print("The script requires 'requests'. Install with: pip install requests")
    sys.exit(1)

OUT_DIR = Path(__file__).resolve().parents[1] / 'data' / '500_images'
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = OUT_DIR / 'manifest.csv'

COMMON_URL_KEYS = ['image_url', 'url', 'link', 'image', 'img', 'imageurl', 'buy link', 'buy_link']


def sanitize_filename_from_url(url):
    try:
        p = urlparse(url)
        name = os.path.basename(p.path)
        if name and '.' in name:
            # ensure no query string
            name = name.split('?')[0]
            return name
    except Exception:
        pass
    return f"img_{uuid.uuid4().hex}.jpg"


def requests_session_with_retries(total_retries=3, backoff_factor=0.3):
    s = requests.Session()
    retries = Retry(total=total_retries, backoff_factor=backoff_factor,
                    status_forcelist=[500, 502, 503, 504], allowed_methods=["GET"])
    s.mount('https://', HTTPAdapter(max_retries=retries))
    s.mount('http://', HTTPAdapter(max_retries=retries))
    return s


def download_image(session, url, out_dir, timeout=15):
    result = {'url': url, 'saved_as': '', 'status': 'failed', 'error': ''}
    try:
        resp = session.get(url, stream=True, timeout=timeout)
        if resp.status_code != 200:
            result['error'] = f"HTTP {resp.status_code}"
            return result
        filename = sanitize_filename_from_url(url)
        out_path = out_dir / filename
        # avoid overwriting: if exists, add suffix
        if out_path.exists():
            stem = out_path.stem
            suffix = out_path.suffix or '.jpg'
            out_path = out_dir / f"{stem}_{uuid.uuid4().hex}{suffix}"
        with open(out_path, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        result['saved_as'] = str(out_path.name)
        result['status'] = 'ok'
        return result
    except Exception as e:
        result['error'] = str(e)
        return result


def detect_url_column(df):
    cols = [c.lower().strip() for c in df.columns]
    for key in COMMON_URL_KEYS:
        if key in cols:
            # return original column name
            return df.columns[cols.index(key)]
    # if any column contains 'http' in values, pick that
    for c in df.columns:
        sample = df[c].astype(str).head(20).tolist()
        if any('http' in s for s in sample):
            return c
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=False, help='CSV file with URLs (default: disease_info.csv)')
    p.add_argument('--url-column', required=False, help='Column name that contains image URLs')
    p.add_argument('--limit', type=int, default=500, help='Maximum number of images to download')
    p.add_argument('--workers', type=int, default=8, help='Number of download worker threads')
    args = p.parse_args()

    csv_path = Path(args.csv) if args.csv else Path(__file__).resolve().parents[1] / 'Flask Deployed App' / 'disease_info.csv'
    if not csv_path.exists():
        print(f"CSV file not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path, encoding='cp1252', dtype=str)
    url_col = args.url_column
    if not url_col:
        url_col = detect_url_column(df)
        if not url_col:
            print('Could not detect URL column in CSV. Provide --url-column')
            print('Available columns:', list(df.columns))
            sys.exit(1)
        print(f"Detected URL column: {url_col}")
    else:
        if url_col not in df.columns:
            print(f"Provided url-column '{url_col}' not in CSV columns: {list(df.columns)}")
            sys.exit(1)

    urls = df[url_col].dropna().astype(str).tolist()
    # filter out non-http
    urls = [u.strip() for u in urls if u and u.strip().lower().startswith('http')]

    if not urls:
        print('No valid http(s) URLs found in the specified column.')
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)

    session = requests_session_with_retries()

    results = []
    downloaded = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(download_image, session, url, OUT_DIR): url for url in urls}
        for fut in as_completed(futures):
            url = futures[fut]
            res = fut.result()
            results.append(res)
            if res.get('status') == 'ok':
                downloaded += 1
            print(f"{res.get('status')}: {url} -> {res.get('saved_as') or res.get('error')}")
            if downloaded >= args.limit:
                print(f"Reached limit {args.limit}")
                break

    # save manifest
    with open(MANIFEST, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['url', 'saved_as', 'status', 'error'])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print('Done. Manifest:', MANIFEST)


if __name__ == '__main__':
    main()
