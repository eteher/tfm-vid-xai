"""Pruebas del servicio de inferencia con el punto de control real."""

from __future__ import annotations

import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import timm
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from src.calibration.metrics import softmax_with_temperature
from src.config import (
    CALIBRATION_FILENAME,
    CLASS_DISPLAY_NAMES,
    METADATA_FILENAME,
    PATHS,
    InferenceSettings,
)
from src.inference.predictor import (
    EmptyUploadError,
    InvalidImageError,
    PayloadTooLargeError,
    Prediction,
    Predictor,
)
from src.preprocessing.deconfounding import (
    DeconfoundingFlags,
    equalize_effective_resolution,
    suppress_background_exg,
)
from src.xai.gradcam import find_terminal_layer
from tests.conftest import (
    ABSTAINED_SAMPLE,
    CONCLUSIVE_SAMPLE,
    YESCA_SAMPLE,
    field_image,
    field_image_path,
)

EXIF_ORIENTATION_TAG = 0x0112
EXIF_ROTATED_90_CW = 6
PROBABILITY_SUM_TOLERANCE = 1e-9
CONCURRENT_WORKERS = 4
INFERENCE_SAMPLES = (
    CONCLUSIVE_SAMPLE,
    ABSTAINED_SAMPLE,
    YESCA_SAMPLE,
    "mildiu/Mildiu_1.jpeg",
    "ood_no_foliar/racimo/Oidio_10.jpeg",
)
BACKBONES = ("mobilenetv2_100", "mobilenetv3_small_100", "efficientnet_b0", "resnet50")
INPUT_SIZE = 224


def decode_data_url(data_url: str) -> Image.Image:
    """Decodifica un ``data:image/png;base64`` y comprueba su formato."""
    prefix, _, payload = data_url.partition(",")
    assert prefix == "data:image/png;base64"
    image = Image.open(io.BytesIO(base64.b64decode(payload, validate=True)))
    assert image.format == "PNG"
    return image


def test_calibration_and_metadata_come_from_exported_files(
    predictor: Predictor, settings: InferenceSettings
) -> None:
    calibration = json.loads(
        (settings.model_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    metadata = json.loads(
        (settings.model_dir / METADATA_FILENAME).read_text(encoding="utf-8")
    )
    assert predictor.architecture == "efficientnet_b0" == metadata["arch"]
    assert predictor.temperature == pytest.approx(calibration["temperature"])
    assert predictor.tau == pytest.approx(calibration["tau"])
    assert predictor.class_names == ("sana", "mildiu", "oidio", "yesca")
    assert predictor.device in {"cpu", "cuda"}


def test_conclusive_leaf_is_diagnosed(predictor: Predictor) -> None:
    result = predictor.predict(field_image(CONCLUSIVE_SAMPLE))
    assert result.is_conclusive
    assert result.top_class == "sana"
    assert result.diagnosis == CLASS_DISPLAY_NAMES["sana"]
    assert result.confidence >= predictor.tau


def test_out_of_domain_sample_abstains_but_keeps_candidate(
    predictor: Predictor,
) -> None:
    result = predictor.predict(field_image(ABSTAINED_SAMPLE))
    assert not result.is_conclusive
    assert result.diagnosis == "No concluyente"
    assert result.top_class in predictor.class_names
    assert result.confidence < predictor.tau
    assert result.abstention_reasons == (
        "baja confianza probabilística",
        "atipicidad latente o cambio de dominio",
    )
    assert any("umbral de rechazo" in note for note in result.notes)
    assert any("atípica" in note for note in result.notes)


@pytest.mark.parametrize("sample", INFERENCE_SAMPLES)
def test_probability_and_abstention_invariants(
    predictor: Predictor, sample: str
) -> None:
    result = predictor.predict(field_image(sample), include_xai=False)
    probabilities = [item.probability for item in result.probabilities]
    assert sum(probabilities) == pytest.approx(1.0, abs=PROBABILITY_SUM_TOLERANCE)
    assert len(probabilities) == len(predictor.class_names)
    assert result.confidence == pytest.approx(max(probabilities))
    assert result.is_conclusive == (result.confidence >= predictor.tau)
    assert result.top_class == predictor.class_names[int(np.argmax(probabilities))]


def test_preprocessing_matches_training_notebook(predictor: Predictor) -> None:
    path = field_image_path(CONCLUSIVE_SAMPLE)
    flags = DeconfoundingFlags.from_metadata(predictor.metadata.get("preprocessing"))
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source).convert("RGB")
    if flags.equalize_resolution:
        oriented = equalize_effective_resolution(oriented, flags.equalized_side_px)
    if flags.suppress_background:
        oriented = suppress_background_exg(oriented)
    notebook_image = oriented.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    normalization = predictor.metadata["normalization"]
    expected = T.Compose(
        [T.ToTensor(), T.Normalize(normalization["mean"], normalization["std"])]
    )(notebook_image).unsqueeze(0)
    tensor, _ = predictor.preprocess(predictor.decode(path.read_bytes()))
    assert tensor.dtype == torch.float32
    assert torch.equal(tensor.cpu(), expected)


def test_probabilities_use_shared_calibration_math(predictor: Predictor) -> None:
    data = field_image(CONCLUSIVE_SAMPLE)
    tensor, _ = predictor.preprocess(predictor.decode(data))
    with torch.inference_mode():
        logits = predictor._model(tensor).float().cpu().numpy()
    expected = softmax_with_temperature(logits, predictor.temperature)[0]
    result = predictor.predict(data, include_xai=False)
    np.testing.assert_allclose(
        [item.probability for item in result.probabilities], expected, atol=1e-12
    )


def test_prediction_is_deterministic(predictor: Predictor) -> None:
    data = field_image(ABSTAINED_SAMPLE)
    first = predictor.predict(data)
    second = predictor.predict(data)
    assert first.probabilities == second.probabilities
    assert first.overlay_data_url == second.overlay_data_url
    assert first.original_data_url == second.original_data_url


def test_xai_outputs_are_valid_png_data_urls(predictor: Predictor) -> None:
    result = predictor.predict(field_image(CONCLUSIVE_SAMPLE))
    assert result.original_data_url is not None
    assert result.overlay_data_url is not None
    for data_url in (result.original_data_url, result.overlay_data_url):
        image = decode_data_url(data_url)
        assert image.size == (INPUT_SIZE, INPUT_SIZE)
        assert image.mode == "RGB"
    original = np.asarray(decode_data_url(result.original_data_url))
    overlay = np.asarray(decode_data_url(result.overlay_data_url))
    assert not np.array_equal(original, overlay)
    assert result.xai_ms > 0.0
    assert result.total_ms >= result.inference_ms


def test_xai_can_be_skipped(predictor: Predictor) -> None:
    result = predictor.predict(field_image(CONCLUSIVE_SAMPLE), include_xai=False)
    assert result.original_data_url is None
    assert result.overlay_data_url is None


def test_yesca_prediction_carries_agronomic_disclaimer(predictor: Predictor) -> None:
    result = predictor.predict(field_image(YESCA_SAMPLE), include_xai=False)
    assert result.top_class == "yesca"
    assert predictor.metadata["agronomic_disclaimer"] in result.notes


def test_non_yesca_prediction_omits_yesca_disclaimer(predictor: Predictor) -> None:
    result = predictor.predict(field_image(CONCLUSIVE_SAMPLE), include_xai=False)
    assert predictor.metadata["agronomic_disclaimer"] not in result.notes


def make_oriented_png(upright: Image.Image) -> bytes:
    """PNG guardado con los píxeles girados y la etiqueta EXIF que los endereza."""
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = EXIF_ROTATED_90_CW
    buffer = io.BytesIO()
    upright.transpose(Image.Transpose.ROTATE_90).save(buffer, format="PNG", exif=exif)
    return buffer.getvalue()


def test_exif_orientation_is_applied_before_resizing(predictor: Predictor) -> None:
    with Image.open(field_image_path(CONCLUSIVE_SAMPLE)) as source:
        upright = source.convert("RGB")
        upright.thumbnail((400, 400))
    decoded = predictor.decode(make_oriented_png(upright))
    assert decoded.size == upright.size
    assert np.array_equal(np.asarray(decoded), np.asarray(upright))


def test_exif_oriented_photo_gives_same_prediction_as_upright(
    predictor: Predictor,
) -> None:
    with Image.open(field_image_path(CONCLUSIVE_SAMPLE)) as source:
        upright = source.convert("RGB")
        upright.thumbnail((400, 400))
    buffer = io.BytesIO()
    upright.save(buffer, format="PNG")
    reference = predictor.predict(buffer.getvalue(), include_xai=False)
    oriented = predictor.predict(make_oriented_png(upright), include_xai=False)
    assert oriented.probabilities == reference.probabilities


def test_empty_upload_is_rejected(predictor: Predictor) -> None:
    with pytest.raises(EmptyUploadError):
        predictor.decode(b"")


def test_non_image_bytes_are_rejected(predictor: Predictor) -> None:
    with pytest.raises(InvalidImageError):
        predictor.decode(b"esto no es una imagen" * 100)


def test_truncated_image_is_rejected(predictor: Predictor) -> None:
    with pytest.raises(InvalidImageError):
        predictor.decode(field_image(CONCLUSIVE_SAMPLE)[:2000])


def test_oversized_payload_is_rejected(
    predictor: Predictor, settings: InferenceSettings
) -> None:
    with pytest.raises(PayloadTooLargeError):
        predictor.decode(b"\x00" * (settings.max_upload_bytes + 1))


def test_extreme_aspect_ratio_is_rejected(predictor: Predictor) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (4000, 100)).save(buffer, format="PNG")
    with pytest.raises(InvalidImageError):
        predictor.decode(buffer.getvalue())


def test_tiny_image_is_rejected(predictor: Predictor) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="PNG")
    with pytest.raises(InvalidImageError):
        predictor.decode(buffer.getvalue())


def test_unlisted_format_is_rejected(predictor: Predictor) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="BMP")
    with pytest.raises(InvalidImageError):
        predictor.decode(buffer.getvalue())


def test_concurrent_gradcam_requests_do_not_collide(predictor: Predictor) -> None:
    samples = (CONCLUSIVE_SAMPLE, ABSTAINED_SAMPLE, YESCA_SAMPLE)
    payloads = [field_image(sample) for sample in samples]
    expected = [predictor.predict(data) for data in payloads]
    jobs = payloads * CONCURRENT_WORKERS
    with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as pool:
        results: list[Prediction] = list(pool.map(predictor.predict, jobs))
    for position, result in enumerate(results):
        reference = expected[position % len(payloads)]
        assert result.probabilities == reference.probabilities
        assert result.overlay_data_url == reference.overlay_data_url


@pytest.mark.parametrize("architecture", BACKBONES)
def test_terminal_layer_is_found_in_every_benchmarked_backbone(
    architecture: str,
) -> None:
    model = timm.create_model(architecture, pretrained=False, num_classes=4).eval()
    layer = find_terminal_layer(model, INPUT_SIZE)
    captured: list[int] = []
    handle = layer.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output.shape[-1])
    )
    with torch.inference_mode():
        model(torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE))
    handle.remove()
    assert captured == [INPUT_SIZE // 32]
    if architecture == "efficientnet_b0":
        assert layer is model.bn2


def test_missing_model_files_raise_file_not_found(tmp_path) -> None:
    broken = InferenceSettings(model_dir=tmp_path, web_dir=PATHS.web_dir)
    with pytest.raises(FileNotFoundError):
        Predictor.load(broken)


def test_agronomic_guidance_covers_adaxial_abaxial_and_yesca_differential(
    predictor: Predictor,
) -> None:
    from src.inference.messages import ADAXIAL_ABAXIAL_NOTE, YESCA_DIFFERENTIAL_NOTE

    assert "envés" in ADAXIAL_ABAXIAL_NOTE and "Plasmopara viticola" in ADAXIAL_ABAXIAL_NOTE
    assert "Colomerus vitis" in ADAXIAL_ABAXIAL_NOTE and "erineas" in ADAXIAL_ABAXIAL_NOTE
    assert "magnesio" in YESCA_DIFFERENTIAL_NOTE and "GLRaV" in YESCA_DIFFERENTIAL_NOTE
    yesca = predictor.predict(field_image(YESCA_SAMPLE), include_xai=False)
    assert YESCA_DIFFERENTIAL_NOTE in yesca.notes
    abstained = predictor.predict(field_image(ABSTAINED_SAMPLE), include_xai=False)
    if not abstained.is_conclusive:
        assert ADAXIAL_ABAXIAL_NOTE in abstained.notes
