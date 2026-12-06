"""Write data/splits/*.json from the saved seed: `uv run python -m eval.make_splits`."""

from .splits import SPLIT_SIZES, write_split_file

if __name__ == "__main__":
    for name in SPLIT_SIZES:
        print(write_split_file(name))
