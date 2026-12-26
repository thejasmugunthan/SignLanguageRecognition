"""Download and keep all ISL-Connect originals for the 50 demo signs plus R3D-18."""
import argparse
import fcntl
import sys

import requests

from scripts.isl_archive import DATA, download, verify_local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Check catalog and disk only")
    mode.add_argument("--verify-only", action="store_true", help="Check local SHA-256 values offline")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    args = parser.parse_args()
    try:
        if args.verify_only:
            print(f"Verified {len(verify_local())} originals and R3D-18.")
        elif args.dry_run:
            download(dry_run=True)
        else:
            DATA.mkdir(parents=True, exist_ok=True)
            with (DATA / ".download.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    parser.error("Another download is already running.")
                download(workers=args.workers)
        return 0
    except (OSError, ValueError, KeyError, requests.RequestException) as exc:
        print(f"Archive stopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Rerun python download_all.py to resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
