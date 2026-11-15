"""Copy existing local originals to configured private OSS without deleting local files."""

import argparse

from research_agent.config import Settings
from research_agent.storage import FileStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Upload; otherwise only count files")
    args = parser.parse_args()
    settings = Settings()
    store = FileStore(settings)
    paths = [p for category in ("uploads", "skills")
             for p in (settings.data_dir / category).glob("*/*") if p.is_file()]
    if not args.apply:
        print(f"Found {len(paths)} local originals; use --apply to upload.")
        return
    if not store.bucket:
        raise SystemExit("OSS credentials are not configured")
    uploaded = 0
    for path in paths:
        key = store.key(path)
        data = path.read_bytes()
        if store.bucket.object_exists(key):
            if store.bucket.get_object(key).read() != data:
                raise SystemExit("Existing object differs; stopped without overwriting it")
            continue
        store.put(path, data)
        if store.bucket.get_object(key).read() != data:
            raise SystemExit("Object verification failed")
        uploaded += 1
    print(f"Verified {len(paths)} originals; uploaded {uploaded}; local files retained.")


if __name__ == "__main__":
    main()
