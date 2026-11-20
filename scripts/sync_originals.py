"""同步旧原件到 OSS，或仅清理已核实与云端逐字节一致的本地副本。"""

import argparse

from research_agent.config import Settings
from research_agent.storage import FileStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--apply", action="store_true", help="Upload missing originals without deleting local files"
    )
    mode.add_argument(
        "--prune-verified",
        action="store_true",
        help="Remove only local copies confirmed identical to OSS",
    )
    args = parser.parse_args()
    settings = Settings()
    store = FileStore(settings)
    paths = [
        p
        for category in ("uploads", "skills")
        for p in (settings.data_dir / category).glob("*/*")
        if p.is_file()
    ]
    if not (args.apply or args.prune_verified):
        print(f"Found {len(paths)} local originals; use --apply to upload.")
        return
    if not store.bucket:
        raise SystemExit("OSS credentials are not configured")
    uploaded = removed = retained = 0
    for path in paths:
        key = store.key(path)
        data = path.read_bytes()
        if store.bucket.object_exists(key):
            with store.bucket.get_object(key) as remote:
                identical = remote.read() == data
            if args.prune_verified:
                if identical and not path.is_symlink() and path.read_bytes() == data:
                    path.unlink()
                    removed += 1
                else:
                    retained += 1
            elif not identical:
                raise SystemExit("Existing object differs; stopped without overwriting it")
            continue
        if args.prune_verified:
            retained += 1
            continue
        store.put(path, data)
        with store.bucket.get_object(key) as remote:
            if remote.read() != data:
                raise SystemExit("Object verification failed")
        uploaded += 1
    print(
        f"Examined {len(paths)} originals; uploaded {uploaded}; removed {removed}; "
        f"local copies retained {retained if args.prune_verified else len(paths)}."
    )


if __name__ == "__main__":
    main()
