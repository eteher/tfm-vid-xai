"""Pruebas del desacoplamiento fuente-clase (igualación de resolución y fondo)."""

from __future__ import annotations

import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.preprocessing.deconfounding import (
    NEUTRAL_FILL,
    DeconfoundingFlags,
    equalize_effective_resolution,
    foliar_fraction_exg,
    prepare_model_input,
    sample_background_fill,
    segment_foliage,
    suppress_background_exg,
)

INPUT_SIDE_PX = 224
LEAF_GREEN = (40, 150, 40)
LESION_BROWN = (120, 70, 30)
SOIL_BROWN = (110, 85, 60)


def synthetic_leaf(side: int = 256) -> Image.Image:
    """Hoja verde con una lesión parda sobre un fondo de tierra."""
    image = Image.new("RGB", (side, side), SOIL_BROWN)
    draw = ImageDraw.Draw(image)
    margin = side // 6
    draw.ellipse((margin, margin, side - margin, side - margin), fill=LEAF_GREEN)
    centre = side // 2
    radius = side // 14
    draw.ellipse(
        (centre - radius, centre - radius, centre + radius, centre + radius), fill=LESION_BROWN
    )
    return image


def test_equalization_reduces_only_large_images() -> None:
    large = Image.new("RGB", (1920, 1080), LEAF_GREEN)
    small = Image.new("RGB", (256, 256), LEAF_GREEN)
    assert equalize_effective_resolution(large).size == (256, 256)
    assert equalize_effective_resolution(small).size == (256, 256)
    assert equalize_effective_resolution(small) is not small


def test_segmentation_keeps_leaf_and_lesion_and_drops_soil() -> None:
    image = synthetic_leaf()
    segmentation = segment_foliage(image)
    assert segmentation.applied
    centre = image.width // 2
    assert segmentation.mask[centre, centre], "la lesión interna debe quedar dentro de la máscara"
    assert not segmentation.mask[2, 2]


def test_background_suppression_is_deterministic_and_neutral() -> None:
    image = synthetic_leaf()
    first = np.asarray(suppress_background_exg(image, NEUTRAL_FILL))
    second = np.asarray(suppress_background_exg(image, NEUTRAL_FILL))
    assert np.array_equal(first, second)
    assert tuple(first[2, 2]) == NEUTRAL_FILL.color
    assert tuple(first[image.height // 2 + 40, image.width // 2]) == LEAF_GREEN


def test_failed_segmentation_returns_original_image() -> None:
    flat = Image.new("RGB", (256, 256), SOIL_BROWN)
    result = suppress_background_exg(flat)
    assert np.array_equal(np.asarray(result), np.asarray(flat))


def test_training_fill_is_seeded_and_within_range() -> None:
    first = [sample_background_fill(random.Random(7)) for _ in range(5)]
    second = [sample_background_fill(random.Random(7)) for _ in range(5)]
    assert first == second
    assert all(96 <= fill.color[0] <= 255 for fill in first)


def test_foliar_fraction_is_resolution_independent() -> None:
    small = foliar_fraction_exg(synthetic_leaf(256))
    large = foliar_fraction_exg(synthetic_leaf(1024))
    assert abs(small - large) < 0.05
    assert 0.2 < small < 0.9


def test_prepare_model_input_without_flags_matches_plain_resize() -> None:
    image = synthetic_leaf(300)
    expected = image.convert("RGB").resize((INPUT_SIDE_PX, INPUT_SIDE_PX), Image.Resampling.BICUBIC)
    result = prepare_model_input(image, DeconfoundingFlags(), INPUT_SIDE_PX)
    assert result.size == (INPUT_SIDE_PX, INPUT_SIDE_PX)
    assert np.array_equal(np.asarray(result), np.asarray(expected))


def test_prepare_model_input_with_flags_neutralizes_background() -> None:
    flags = DeconfoundingFlags(equalize_resolution=True, suppress_background=True)
    result = np.asarray(prepare_model_input(synthetic_leaf(512), flags, INPUT_SIDE_PX))
    assert result.shape == (INPUT_SIDE_PX, INPUT_SIDE_PX, 3)
    assert tuple(result[2, 2]) == NEUTRAL_FILL.color


def test_flags_roundtrip_and_missing_metadata_default() -> None:
    flags = DeconfoundingFlags(equalize_resolution=True, suppress_background=True)
    assert DeconfoundingFlags.from_metadata(flags.to_metadata()) == flags
    assert DeconfoundingFlags.from_metadata(None) == DeconfoundingFlags()
    assert DeconfoundingFlags.from_metadata({}) == DeconfoundingFlags()


def leaf_with_open_necrosis(side: int = 256) -> Image.Image:
    """Hoja con una mancha necrótica interior que comunica con el exterior por una fisura."""
    image = synthetic_leaf(side)
    draw = ImageDraw.Draw(image)
    centre = side // 2
    draw.ellipse((centre - 30, centre - 30, centre + 30, centre + 30), fill=SOIL_BROWN)
    draw.rectangle((centre - 2, centre + 20, centre + 2, side), fill=SOIL_BROWN)
    return image


def test_fill_internal_holes_is_off_by_default_and_bit_identical() -> None:
    image = leaf_with_open_necrosis()
    default = segment_foliage(image)
    explicit = segment_foliage(image, fill_internal_holes=False)
    assert np.array_equal(default.mask, explicit.mask)
    first = np.asarray(suppress_background_exg(image))
    second = np.asarray(suppress_background_exg(image, fill_internal_holes=False))
    assert np.array_equal(first, second)


def test_fill_internal_holes_never_removes_foliage_and_closes_pockets() -> None:
    from scipy import ndimage

    image = leaf_with_open_necrosis()
    base = segment_foliage(image).mask
    filled = segment_foliage(image, fill_internal_holes=True).mask
    assert (filled | base).sum() == filled.sum(), "solo puede añadir lámina foliar"
    assert np.array_equal(filled, ndimage.binary_fill_holes(filled)), "no deben quedar huecos"


def test_letterbox_preserves_aspect_ratio_with_neutral_padding() -> None:
    from src.preprocessing.deconfounding import equalize_and_letterbox

    wide = Image.new("RGB", (1920, 1080), (10, 200, 10))
    boxed = equalize_and_letterbox(wide, 256)
    assert boxed.size == (256, 256)
    pixels = np.asarray(boxed)
    assert tuple(pixels[0, 128]) == (128, 128, 128)
    assert tuple(pixels[255, 128]) == (128, 128, 128)
    assert tuple(pixels[128, 128]) == (10, 200, 10)
    covered = (pixels != 128).any(axis=-1).any(axis=1).sum()
    assert covered == pytest.approx(256 * 1080 / 1920, abs=2)


def test_letterbox_is_identity_for_square_256_and_never_upsamples() -> None:
    from src.preprocessing.deconfounding import equalize_and_letterbox

    square = Image.fromarray(np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8))
    assert np.array_equal(np.asarray(equalize_and_letterbox(square, 256)), np.asarray(square))
    small = Image.new("RGB", (100, 60), (1, 2, 3))
    boxed = np.asarray(equalize_and_letterbox(small, 256))
    assert tuple(boxed[128, 128]) == (1, 2, 3)
    assert tuple(boxed[0, 0]) == (128, 128, 128)


def test_prepare_model_input_uses_letterbox_flag_and_metadata_roundtrip() -> None:
    wide = Image.new("RGB", (1600, 900), (20, 180, 30))
    flags = DeconfoundingFlags(equalize_resolution=True, letterbox_square=True)
    assert DeconfoundingFlags.from_metadata(flags.to_metadata()) == flags
    assert DeconfoundingFlags.from_metadata({"equalize_resolution": True}).letterbox_square is False
    isotropic = np.asarray(prepare_model_input(wide, flags, 224))
    squashed = np.asarray(prepare_model_input(wide, DeconfoundingFlags(equalize_resolution=True), 224))
    assert isotropic.shape == (224, 224, 3)
    assert tuple(isotropic[2, 112]) == (128, 128, 128)
    assert tuple(squashed[2, 112]) != (128, 128, 128)
