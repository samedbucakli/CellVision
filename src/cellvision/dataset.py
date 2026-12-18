import hashlib
from pathlib import Path
import subprocess
from zipfile import ZipFile

import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
BASE = "https://data.broadinstitute.org/bbbc/BBBC039/"
HASHES = {
    "metadata.zip": "a2c1f900bed9ba92a99553efd4c2ae98598433691c7401d818653ab61110deb2",
    "masks.zip": "f9e6043d8ca56344a4886f96a700d804d6ee982f31e2b2cd3194af2a053c2710",
    "images.zip": "6f30a5d4fe38c928ded972704f085975f8dc0d65d9aa366df00e5a9d449fddd7",
}


def archive(name):
    path = DATA / "raw" / "archives" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(".part")
        subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", str(temp), BASE + name],
                       check=True)
    else:
        temp = path
    with temp.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != HASHES[name]:
            raise ValueError(f"SHA-256 uyuşmuyor. Arşivi kontrol edin: {temp}")
    if temp != path:
        temp.replace(path)
    return ZipFile(path)


def sample_ids(split):
    filename = {"tune": "validation.txt", "test": "test.txt"}[split]
    return (DATA / filename).read_text(encoding="utf8").splitlines()


def decode_labels(bgr):
    red = bgr[:, :, 2]
    labels = np.zeros(red.shape, np.uint16)
    offset = 0
    for color in np.unique(red):
        if color == 0:
            continue
        region = red == color
        count, parts = cv2.connectedComponents(region.astype(np.uint8), connectivity=8)
        labels[region] = parts[region] + offset
        offset += count - 1
    return labels


def read_pair(name):
    image = cv2.imread(str(DATA / "raw" / f"{name}.tif"), cv2.IMREAD_UNCHANGED)
    labels = cv2.imread(str(DATA / "reference" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    if image is None or labels is None:
        raise FileNotFoundError(f"{name} için önce python -m cellvision.dataset çalıştırın")
    if (image.shape != (520, 696) or labels.shape != image.shape
            or image.dtype != np.uint16 or labels.dtype != np.uint16):
        raise ValueError(f"Boyut veya veri türü hatalı: {name}")
    return image, labels


def main():
    ids = []
    with archive("metadata.zip") as metadata:
        for split, source in (("tune", "validation"), ("test", "test")):
            lines = metadata.read(f"metadata/{source}.txt").decode().splitlines()
            names = [Path(line).stem for line in lines]
            if names != sample_ids(split) or len(names) != 50:
                raise ValueError(f"Resmî listeyle uyuşmuyor: {split}")
            ids.extend(names)
    if len(set(ids)) != 100:
        raise ValueError("Tekrarlanan örnek kimliği")

    output = DATA / "reference"
    output.mkdir(exist_ok=True)
    with archive("masks.zip") as masks, archive("images.zip") as images:
        for name in ids:
            raw = images.read(f"images/{name}.tif")
            (DATA / "raw" / f"{name}.tif").write_bytes(raw)
            png = masks.read(f"masks/{name}.png")
            labels = decode_labels(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR))
            target = output / f"{name}.png"
            if not cv2.imwrite(str(target), labels):
                raise OSError(target)
            _, saved = read_pair(name)
            if not np.array_equal(labels, saved):
                raise ValueError(f"Etiket kaybı: {name}")
    print("BBBC039 v1 hazır. 50 ayar ve 50 test çifti doğrulandı.")


if __name__ == "__main__":
    main()
