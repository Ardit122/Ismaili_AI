
import hashlib
import re
import time
from io import BytesIO

import easyocr
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# =========================================
# ISMAILI AI - VERSIONI 0.7
# CLEAN DEMO
# =========================================

st.set_page_config(
    page_title="Ismaili AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MAX_IMAGE_SIZE = 1400

# =========================================
# DIZAJNI
# =========================================

st.markdown("""
<style>
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(120deg, #0f172a, #1e40af);
        padding: 28px;
        border-radius: 16px;
        margin-bottom: 25px;
        color: white;
    }

    .hero h1 {
        color: white;
        margin: 0;
        font-size: 36px;
    }

    .hero p {
        color: #dbeafe;
        margin-top: 8px;
        margin-bottom: 0;
    }

    .result-box {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        padding: 20px;
        border-radius: 14px;
        margin-top: 15px;
    }

    .result-label {
        color: #475569;
        font-size: 14px;
    }

    .result-value {
        color: #0f172a;
        font-size: 34px;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# =========================================
# OCR
# =========================================

@st.cache_resource(show_spinner="Duke ngarkuar AI...")
def load_ocr():
    return easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False
    )


def prepare_image(image_bytes):
    image = Image.open(BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image.thumbnail(
        (MAX_IMAGE_SIZE, MAX_IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    return np.array(image)


def normalize_text(text):
    return (
        text.lower()
        .replace("ë", "e")
        .replace(",", ".")
        .strip()
    )


def extract_number(text):
    match = re.search(
        r"(?<!\d)\d+(?:\.\d+)?(?!\d)",
        text
    )

    return float(match.group()) if match else None


def get_center(box):
    x = sum(p[0] for p in box) / 4
    y = sum(p[1] for p in box) / 4
    return x, y


def get_dimensions(results):
    items = []

    for box, text, confidence in results:
        x, y = get_center(box)

        items.append({
            "text": normalize_text(text),
            "x": x,
            "y": y,
            "confidence": float(confidence)
        })

    labels = {
        "wall_length": [],
        "wall_height": [],
        "window_width": [],
        "window_height": []
    }

    for item in items:
        text = item["text"]

        if "dritares" in text:
            if "gjeresia" in text:
                labels["window_width"].append(item)
            elif "lartesia" in text:
                labels["window_height"].append(item)

        elif "gjatesia" in text:
            labels["wall_length"].append(item)

        elif "lartesia" in text:
            labels["wall_height"].append(item)

    dimensions = {
        key: None for key in labels
    }

    used_numbers = set()

    for key, label_items in labels.items():
        for label in label_items:
            value = extract_number(label["text"])

            if value is not None and value > 0:
                dimensions[key] = {
                    "value": value,
                    "confidence": label["confidence"]
                }
                break

    number_items = []

    for index, item in enumerate(items):
        text = item["text"]

        if any(
            word in text
            for word in [
                "gjatesia",
                "lartesia",
                "gjeresia"
            ]
        ):
            continue

        value = extract_number(text)

        if value is not None and value > 0:
            number_items.append({
                "index": index,
                "value": value,
                "x": item["x"],
                "y": item["y"],
                "confidence": item["confidence"]
            })

    pairs = []

    for key, label_items in labels.items():
        if dimensions[key] is not None:
            continue

        for label in label_items:
            for number in number_items:

                dx = number["x"] - label["x"]
                dy = number["y"] - label["y"]

                distance = (
                    dx ** 2 + dy ** 2
                ) ** 0.5

                if dy < -10:
                    distance += 80

                pairs.append((
                    distance,
                    key,
                    number
                ))

    pairs.sort(key=lambda x: x[0])

    for distance, key, number in pairs:

        if dimensions[key] is not None:
            continue

        if number["index"] in used_numbers:
            continue

        dimensions[key] = {
            "value": number["value"],
            "confidence": number["confidence"]
        }

        used_numbers.add(number["index"])

    return dimensions


@st.cache_data(show_spinner=False)
def analyze_photo(image_bytes):

    start = time.perf_counter()

    image_array = prepare_image(image_bytes)
    reader = load_ocr()

    results = reader.readtext(
        image_array,
        detail=1,
        paragraph=False,
        batch_size=1,
        canvas_size=1400,
        mag_ratio=1.0
    )

    dimensions = get_dimensions(results)

    elapsed = time.perf_counter() - start

    return results, dimensions, elapsed


# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="hero">
    <h1>🏠 Ismaili AI</h1>
    <p>
        Smart Renovation Estimator —
        Analiza inteligjente e sipërfaqeve
        për renovime të brendshme.
    </p>
</div>
""", unsafe_allow_html=True)

st.subheader("Analiza e fotografisë")

st.write(
    "Ngarko fotografinë e murit me dimensionet "
    "e shënuara. AI lexon dimensionet dhe "
    "llogarit sipërfaqen."
)

uploaded_file = st.file_uploader(
    "Zgjidh fotografinë",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    image_hash = hashlib.sha256(
        image_bytes
    ).hexdigest()

    image = Image.open(BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image)

    left, right = st.columns(
        [1.1, 1],
        gap="large"
    )

    with left:
        st.subheader("Fotografia e ngarkuar")

        st.image(
            image,
            use_container_width=True
        )

    with right:
        st.subheader("Analiza inteligjente")

        if st.button(
            "🔍 Analizo fotografinë",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Duke analizuar..."):

                start = time.perf_counter()

                results, dimensions, elapsed = (
                    analyze_photo(image_bytes)
                )

                total_time = time.perf_counter() - start

            st.session_state["analysis"] = {
                "hash": image_hash,
                "results": results,
                "dimensions": dimensions,
                "time": total_time
            }

        analysis = st.session_state.get("analysis")

        if (
            analysis is not None
            and analysis["hash"] == image_hash
        ):

            st.success("Analiza u përfundua me sukses!")

            st.caption(
                f"Koha e analizës: "
                f"{analysis['time']:.2f} sekonda"
            )

            dimensions = analysis["dimensions"]

            def dimension_value(key):
                item = dimensions.get(key)
                return float(item["value"]) if item else 0.0

            st.markdown("### Dimensionet e murit")

            length = st.number_input(
                "Gjatësia (m)",
                min_value=0.0,
                value=dimension_value("wall_length"),
                step=0.1,
                key=f"length_{image_hash}"
            )

            height = st.number_input(
                "Lartësia (m)",
                min_value=0.0,
                value=dimension_value("wall_height"),
                step=0.1,
                key=f"height_{image_hash}"
            )

            if length > 0 and height > 0:

                area = length * height

                st.markdown(
                    '<div class="result-box">'
                    '<div class="result-label">'
                    'Sipërfaqja totale e murit'
                    '</div>'
                    f'<div class="result-value">'
                    f'{area:.2f} m²'
                    '</div></div>',
                    unsafe_allow_html=True
                )

            else:
                st.warning(
                    "Kontrollo dimensionet e murit."
                )

            st.markdown("### Dimensionet e identifikuara")

            names = {
                "wall_length": "Gjatësia e murit",
                "wall_height": "Lartësia e murit",
                "window_width": "Gjerësia e dritares",
                "window_height": "Lartësia e dritares"
            }

            rows = []

            for key, name in names.items():
                item = dimensions.get(key)

                if item is not None:
                    rows.append({
                        "Elementi": name,
                        "Dimensioni": f"{item['value']:.2f} m",
                        "Siguria OCR": (
                            f"{item['confidence'] * 100:.0f}%"
                        )
                    })

            if rows:
                st.dataframe(
                    rows,
                    use_container_width=True,
                    hide_index=True
                )

            with st.expander("Detajet teknike të OCR"):
                for box, text, confidence in (
                    analysis["results"]
                ):
                    st.write(
                        f"{text} "
                        f"(siguria: {confidence:.2f})"
                    )

        else:
            st.info(
                "Kliko butonin për të filluar analizën."
            )

else:
    st.info(
        "Ngarko një fotografi për të filluar analizën."
    )
