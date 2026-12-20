import os
import tempfile
from urllib.request import urlopen


LABEL_URL = "https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv"


def prepare_labels(input_dir, cache_dir):
    """Use supplied labels first and download only if they are missing."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Missing input directory {input_dir}. See Dataset in README.md.")
    supplied = next(input_dir.rglob("fer2013new.csv"), None)
    if supplied is not None:
        return supplied
    cache_dir.mkdir(parents=True, exist_ok=True)
    label_path = cache_dir / "fer2013new.csv"
    if not label_path.is_file():
        print("Downloading FERPlus labels from Microsoft")
        with urlopen(LABEL_URL, timeout=60) as response:
            data = response.read()
        if b"neutral" not in data[:256].lower() or b"contempt" not in data[:256].lower():
            raise ValueError("Expected the FERPlus label CSV. Provide fer2013new.csv in the data directory.")
        with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, label_path)
    return label_path
