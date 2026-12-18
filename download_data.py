"""Download the public UCI dataset into the ignored data folder."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import csv
import subprocess
import sys

URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
target = Path("data/diabetic_data.csv")

def extract(blob, output):
    with ZipFile(BytesIO(blob)) as archive:
        name, = [n for n in archive.namelist() if Path(n).name == output.name]
        raw = archive.read(name)
    rows = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    if "readmitted" not in (rows.fieldnames or []) or sum(1 for _ in rows) != 101766:
        raise ValueError("Unexpected UCI file. Check the source before continuing.")
    output.parent.mkdir(exist_ok=True)
    with output.open("xb") as file:
        file.write(raw)

if __name__ == "__main__":
    if target.exists():
        print("Keeping existing file:", target)
    else:
        if sys.platform == "darwin":
            # Use macOS curl so Python does not need a separate CA bundle.
            try:
                blob = subprocess.check_output([
                    "/usr/bin/curl", "-q", "--fail", "--show-error", "--silent",
                    "--location", "--proto", "=https", "--max-time", "120", URL
                ])
            except subprocess.CalledProcessError:
                sys.exit("Download failed. No dataset was saved.")
        else:
            with urlopen(URL, timeout=120) as response:
                blob = response.read()
        extract(blob, target)
        print("Saved 101,766 encounters to", target)
