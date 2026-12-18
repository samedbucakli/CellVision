import cv2
import numpy as np

from .dataset import DATA, read_pair, sample_ids
from .preprocessing import preprocess


def panel(image, labels, name):
    stages = preprocess(image)
    overlay = cv2.cvtColor(stages.gray, cv2.COLOR_GRAY2BGR)
    overlay[stages.mask > 0] = (0.55 * overlay[stages.mask > 0] + [30, 110, 0])
    edges = cv2.morphologyEx(labels, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    overlay[edges > 0] = (255, 65, 255)

    y, x = image.shape[0] // 2 - 120, image.shape[1] // 2 - 120
    cells = []
    for frame in (stages.gray, stages.filtered, stages.clahe, stages.otsu, stages.mask, overlay):
        crop = frame[y:y + 240, x:x + 240]
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        cells.append(cv2.copyMakeBorder(crop, 0, 0, 4, 4, cv2.BORDER_CONSTANT))
    row = np.hstack(cells)
    title = np.zeros((36, row.shape[1], 3), np.uint8)
    cv2.putText(title, name, (5, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (200, 210, 220), 1, cv2.LINE_AA)
    return np.vstack([title, row])


def main():
    header = np.zeros((50, 248 * 6, 3), np.uint8)
    for i, title in enumerate(("Gri", "Gauss", "CLAHE", "Otsu", "Morfoloji", "Maske + referans")):
        cv2.putText(header, title, (248 * i + 6, 33), cv2.FONT_HERSHEY_SIMPLEX,
                    .7, (255, 255, 255), 2, cv2.LINE_AA)
    rows = [header]
    for name in sample_ids("tune")[:3]:
        rows.append(panel(*read_pair(name), name))
    path = DATA.parent / "results" / "on_isleme.png"
    path.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(path)
    print(path)


if __name__ == "__main__":
    main()
