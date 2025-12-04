This folder will contain the downloaded 500-image dataset.

Usage:
- The downloader script is located at `scripts/fetch_images.py`.
- Run the script from the repository root (where `scripts/` lives):

  python scripts/fetch_images.py --csv path/to/urls.csv --url-column image_url --limit 500

The script writes a `manifest.csv` with columns: url, saved_as, status, error.

Files are saved with their original filename when possible. Re-running the script will skip duplicates by creating unique suffixes.
