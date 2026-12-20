from pathlib import Path

from src.common import config, require, save, sha


def download():
    from huggingface_hub import hf_hub_download

    for name, spec in config("baseline")["models"].items():
        folder = Path("models") / name
        if (folder / "revision.json").exists() and all(
            (folder / f).is_file() for f in spec["files"]
        ):
            from src.common import load

            weights = folder / spec["weights"]
            if (
                load(folder / "revision.json") == spec
                and weights.is_file()
                and sha(weights) == spec["sha256"]
            ):
                continue
        for filename in [*spec["files"], spec["weights"]]:
            hf_hub_download(
                repo_id=spec["repo"], revision=spec["revision"], filename=filename, local_dir=folder
            )
        require(sha(folder / spec["weights"]) == spec["sha256"], "Ошибка хеша " + name)
        save(folder / "revision.json", spec)


if __name__ == "__main__":
    download()
