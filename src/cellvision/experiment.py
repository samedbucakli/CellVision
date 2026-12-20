import csv
from statistics import mean, median
from time import perf_counter_ns

import cv2
import numpy as np

from .dataset import DATA, read_pair, sample_ids
from .metrics import evaluate
from .preprocessing import preprocess
from .segmentation import connected_components, watershed
from .segmentation_preview import overlay


def benchmark(mask):
    methods = {"cc": connected_components, "ws": watershed}
    times = {key: [] for key in methods}
    results = {key: method(mask) for key, method in methods.items()}
    for order in (methods, list(reversed(methods))) * 2:
        for key in order:
            method = methods[key]
            start = perf_counter_ns()
            result = method(mask)
            elapsed = perf_counter_ns() - start
            times[key].append(elapsed / 1e6)
            results[key] = result
    return {key: (results[key], median(times[key])) for key in methods}


def run_experiment():
    names = sample_ids("test")
    if len(names) != 50 or len(set(names)) != 50 or set(names) & set(sample_ids("tune")):
        raise ValueError("50 benzersiz ve ayrılmış test görüntüsü gerekli")
    rows = []
    for name in names:
        image, reference = read_pair(name)
        mask = preprocess(image).mask
        row = dict(image=name)
        for key, (result, ms) in benchmark(mask).items():
            if not np.array_equal(result.labels > 0, mask > 0):
                raise ValueError(f"{name} {key} ön planı değişti")
            scores = evaluate(reference, result.labels)
            row["reference"] = scores.pop("reference")
            if result.count != scores["predicted"]:
                raise ValueError(f"{name} {key} etiket sayısı tutarsız")
            row.update({f"{key}_{field}": value for field, value in scores.items()})
            row[f"{key}_ms"] = ms
        rows.append(row)
    return rows


def summarize(rows):
    summary = []
    for key in ("cc", "ws"):
        values = dict(method=key, images=len(rows), reference=mean(r["reference"] for r in rows))
        for field in ("predicted", "error", "iou", "dice", "ms"):
            values[field] = mean(r[f"{key}_{field}"] for r in rows)
        summary.append(values)
    return summary


def save_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def error_chart(rows):
    ordered = sorted(rows, key=lambda row: row["cc_error"])
    canvas = np.full((500, 1120, 3), 255, np.uint8)
    ink, blue, orange = (65, 44, 28), (172, 97, 12), (28, 88, 211)

    def label(text, x, y, color=ink, size=.55):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    label("BBBC039  /  Mutlak sayim hatasi", 40, 40, size=.85)
    label("CC (8)", 790, 40, blue, .7)
    label("Watershed", 910, 40, orange, .7)
    limit = max(10, 10 * ((max(max(r["cc_error"], r["ws_error"]) for r in rows) + 9) // 10))

    def height(error):
        return 420 - round(340 * error / limit)

    for tick in range(0, limit + 1, 10):
        y = height(tick)
        cv2.line(canvas, (70, y), (1080, y), (237, 233, 227))
        label(str(tick), 32, y + 5)
    for i, row in enumerate(ordered):
        x = 85 + round(980 * i / max(1, len(rows) - 1))
        top, bottom = height(row["cc_error"]), height(row["ws_error"])
        cv2.line(canvas, (x, top), (x, bottom), (202, 192, 183), 2)
        cv2.circle(canvas, (x, top), 5, blue, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, bottom), 5, orange, -1, cv2.LINE_AA)
        if i == 0 or (i + 1) % 5 == 0:
            label(str(i + 1), x - 9, 447)
    label("CC hatasina gore siralanan test goruntuleri", 360, 483)
    return canvas


def analyze_error(rows):
    worst = max(rows, key=lambda r: r["ws_error"])
    image, reference = read_pair(worst["image"])
    stages = preprocess(image)
    cc = connected_components(stages.mask)
    ws = watershed(stages.mask)
    owners = []
    for identity in np.unique(reference[reference > 0]):
        hits = np.bincount(ws.labels[reference == identity], minlength=ws.count + 1)
        hits[0] = 0
        owners.append(int(hits.argmax()))
    counts = np.bincount(owners, minlength=ws.count + 1)
    largest = 1 + counts[1:].argmax()
    print(worst["image"], "· Referans / CC / WS", worst["reference"],
          worst["cc_predicted"], worst["ws_predicted"])
    print("Ön planla kesişmeyen", counts[0], "· En kalabalık WS etiketine düşen", counts[largest])
    y, x = np.nonzero(ws.labels == largest)
    left = min(max(0, int(x.mean()) - 120), image.shape[1] - 240)
    top = min(max(0, int(y.mean()) - 120), image.shape[0] - 240)
    frames = [overlay(stages.gray, labels) for labels in (cc.labels, ws.labels, reference)]
    return np.hstack([frame[top:top+240, left:left+240] for frame in frames])


def main():
    rows = run_experiment()
    output = DATA.parent / "results"
    output.mkdir(exist_ok=True)
    save_csv(output / "test.csv", rows)
    summary = summarize(rows)
    save_csv(output / "ozet.csv", summary)
    for record in summary:
        print(record)
    for name, frame in (("hatalar", error_chart(rows)), ("hata_ornegi", analyze_error(rows))):
        if not cv2.imwrite(str(output / f"{name}.png"), frame):
            raise OSError(name)


if __name__ == "__main__":
    main()
