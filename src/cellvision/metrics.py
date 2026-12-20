import numpy as np


def evaluate(reference, prediction):
    if reference.shape != prediction.shape:
        raise ValueError("Etiket boyutları eşleşmeli")
    for labels in (reference, prediction):
        if (labels.ndim != 2 or not labels.size or labels.dtype.kind not in "biu"
                or np.any(labels < 0)):
            raise ValueError("İki boyutlu, negatif olmayan tam sayı etiketleri bekleniyor")

    actual, predicted = reference > 0, prediction > 0
    intersection = np.count_nonzero(actual & predicted)
    total = np.count_nonzero(actual) + np.count_nonzero(predicted)
    truth = np.unique(reference[actual]).size
    estimate = np.unique(prediction[predicted]).size
    return dict(reference=truth, predicted=estimate, error=abs(truth - estimate),
                iou=intersection / (total - intersection) if total else 1.0,
                dice=2 * intersection / total if total else 1.0)
