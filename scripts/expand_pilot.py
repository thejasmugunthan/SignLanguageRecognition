"""Expand only training signers, keeping the original evaluation clips fixed."""
import json
from concurrent.futures import ThreadPoolExecutor
from scripts import download_connect as source


def main():
    data = source.DATA
    catalog = json.loads((data / "catalog.json").read_text())
    if catalog["sha"] != source.REV:
        raise ValueError("Unexpected dataset revision")
    labels = set(json.loads((data / "pilot.json").read_text()))
    original = set(source.paths(catalog, labels, False))
    train = {f"user{i:03}" for i in range(1, 10)}
    paths = sorted(original | {p for p in source.paths(catalog, labels, True)
                              if p.parts[1] in train and p.stem.split("__")[0].split("_")[-1] in labels})
    output = data / "expanded"
    source.DATA = output
    def prepare(path):
        if path in original:
            dest = output / path
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.exists():
                dest.symlink_to((data / path).resolve(strict=True))
            return dest.samefile(data / path)
        return source.fetch(path)
    try:
        with ThreadPoolExecutor(max_workers=10) as pool:
            for i, ok in enumerate(pool.map(prepare, paths), 1):
                if not ok:
                    raise RuntimeError(paths[i-1])
                if i % 100 == 0 or i == len(paths):
                    print(f"{i}/{len(paths)} {i/len(paths):.1%}", flush=True)
    finally:
        source.DATA = data


if __name__ == "__main__":
    main()
