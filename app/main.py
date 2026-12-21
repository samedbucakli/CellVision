import cv2
import streamlit as st

from cellvision.dataset import read_pair, sample_ids
from cellvision.demo import compare_image, decode_upload
from cellvision.metrics import evaluate
from cellvision.segmentation_preview import overlay


def source():
    mode, picker = st.columns([2, 3])
    choice = mode.radio("Görüntü kaynağı", ["Örnek seç", "Dosya yükle"], horizontal=True)
    if choice == "Örnek seç":
        key = picker.selectbox("BBBC039 ayar görüntüsü", sample_ids("tune")[:3],
                               format_func=lambda s: s.split("_w")[0].removeprefix("IXMtest_"))
        return read_pair(key)
    upload = picker.file_uploader("PNG, JPEG veya TIFF · 8 veya 16 bit", max_upload_size=10)
    if upload is None:
        st.info("Koyu zeminde parlak çekirdeklerin bulunduğu tek kareli bir görüntü seçin.")
        st.stop()
    return decode_upload(upload.getvalue()), None


def gallery(items):
    for column, (title, frame) in zip(st.columns(len(items)), items):
        column.markdown(f"**{title}**")
        column.image(frame, channels="BGR" if frame.ndim == 3 else "RGB",
                     width="stretch", output_format="PNG")


def main():
    st.set_page_config(page_title="CellVision · Çekirdek sayımı", layout="wide")
    st.title("CellVision · Çekirdek sayımı")
    try:
        image, reference = source()
        original, stages, cc, ws = compare_image(image)
    except OSError:
        st.error("Örnek veriler eksik. Depo kökünde PYTHONPATH=src python -m cellvision.dataset çalıştırın.")
        return
    except ValueError as exc:
        st.error(str(exc))
        return
    except cv2.error:
        st.error("Görüntü işlenemedi. Tek kareli, 8 veya 16 bit bir görüntü deneyin.")
        return

    h, w = stages.gray.shape
    st.caption(f"{w} × {h} piksel · {image.dtype.itemsize * 8} bit · Sarı çizgiler etiket sınırlarını gösterir.")
    gallery([("Orijinal", original),
             (f"Bağlı bileşenler · {cc.count}", overlay(stages.gray, cc.labels)),
             (f"Watershed · {ws.count}", overlay(stages.gray, ws.labels))])
    if reference is not None:
        a, b = evaluate(reference, cc.labels), evaluate(reference, ws.labels)
        st.markdown(f"**Referans {a['reference']}**　 Mutlak sayım hatası　 "
                    f"Bağlı bileşenler **{a['error']}** · Watershed **{b['error']}**")
        st.caption(f"Ortak ön plan · IoU {a['iou']:.4f} · Dice {a['dice']:.4f} "
                   "· Bu iki ölçü, temas eden çekirdeklerin ayrılıp ayrılmadığını göstermez.")
    else:
        st.caption("Bu dosyanın referansı yok. Her iki sayı da tahmindir.")
    st.subheader("Ön işleme")
    gallery([("Gri tonlar", stages.gray), ("Gauss filtresi", stages.filtered),
             ("CLAHE", stages.clahe), ("Otsu eşiği", stages.otsu), ("Son maske", stages.mask)])
    st.caption("Son maskede beyaz pikseller sayılacak alanı gösterir. İki yöntem de aynı maskeyi kullanır.")


if __name__ == "__main__":
    main()
