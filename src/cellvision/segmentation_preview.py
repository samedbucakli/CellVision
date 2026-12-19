import cv2
import numpy as np

from .dataset import DATA, read_pair, sample_ids
from .preprocessing import preprocess
from .segmentation import connected_components, watershed


def overlay(gray, labels):
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    inside = labels > 0
    frame[inside] = frame[inside] * .65 + [65, 46, 0]
    edges = cv2.erode(labels.astype(np.float32), np.ones((3, 3), np.uint8)) != labels
    frame[edges] = (70, 210, 255)
    return frame


def panel(name):
    image, reference = read_pair(name)
    stages = preprocess(image)
    cc = connected_components(stages.mask)
    ws = watershed(stages.mask)
    print(name, cc.count, ws.count)
    y, x = np.array(image.shape) // 2 - 120
    cells = []
    for title, frame in (
        (name.split('_w')[0].removeprefix('IXMtest_'), cv2.cvtColor(stages.gray, cv2.COLOR_GRAY2BGR)),
        (f"CC (8)   {cc.count}", overlay(stages.gray, cc.labels)),
        (f"Watershed   {ws.count}", overlay(stages.gray, ws.labels)),
        ("Referans", overlay(stages.gray, reference)),
    ):
        crop = frame[y:y + 240, x:x + 240]
        cell = cv2.copyMakeBorder(crop, 40, 4, 4, 4, cv2.BORDER_CONSTANT)
        cv2.putText(cell, title, (6, 27), cv2.FONT_HERSHEY_SIMPLEX,
                    .62, (230, 230, 230), 1, cv2.LINE_AA)
        cells.append(cell)
    return np.hstack(cells)


def main():
    rows = [panel(name) for name in sample_ids("tune")[:3]]
    path = DATA.parent / "results" / "segmentasyon.png"
    path.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(path)


if __name__ == "__main__":
    main()
