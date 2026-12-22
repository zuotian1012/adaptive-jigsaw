"""Partition the remaining official validation sources before any evaluation."""
from pathlib import Path
from hashlib import sha256
import json
import requests

data = Path(__file__).resolve().parents[1] / "data"
revision = "636aee0513ce75488f455555d1ad8f595c5c5044"
index_sha = "da5f493ced151aba6d056fe489f3eaf2d3627ae08027a85a582a99c853387d33"
seed = "autojigsaw-dev256-v1"
grids = (4, 8, 12, 16)


def load(name):
    return json.loads((data / name).read_text(encoding="utf-8-sig"))


def main():
    response = requests.get(
        f"https://huggingface.co/datasets/ShawnLi02/JigShape-Train/raw/{revision}/split_index.json",
        timeout=30)
    response.raise_for_status()
    assert sha256(response.content).hexdigest() == index_sha
    splits = response.json()["splits"]
    val = set(splits["validation"])
    assert len(val) == 250 and val.isdisjoint(splits["train"]) and val.isdisjoint(splits["test"])
    old, test = load("dev48.json"), load("test96.json")
    used = {r["source"] for r in old + test}
    assert len(used) == 36 and used <= val
    assert {(r["source"], r["grid"]) for r in old+test} == {(s,g) for s in used for g in grids}
    assert {r["source"] for r in load("demo.json")} <= used
    selected = []
    for dataset, count in [("DIV2K", 3), ("DIV8K", 3), ("Unsplash", 58)]:
        pool = [s for s in val-used if s.startswith(dataset+"_")]
        selected.extend(sorted(pool, key=lambda s: sha256(f"{seed}:{s}".encode()).digest())[:count])
    reserved = val-used-set(selected)
    assert len(reserved) == 150 and len(set(selected)) == 64
    def specs(sources):
        return [dict(source=s, grid=g, split="validation") for s in sorted(sources) for g in grids]
    new = specs(selected)
    for name, rows in [("dev256.json", new), ("dev304.json", old+new), ("holdout600.json", specs(reserved))]:
        path = data / name
        if path.exists():
            assert load(name) == rows
        else:
            path.write_text(json.dumps(rows, indent=2)+"\n", encoding="utf8")
        print(name, len(rows), sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
