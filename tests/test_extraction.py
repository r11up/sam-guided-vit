import numpy as np
import pytest

from epigraphnet.segmentation.sam2_segmenter import extract_symbol


def _fixture():
    image = np.full((40, 40, 3), 120, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:20, 10:20] = True  # 10x10 symbol region
    bbox = (8.0, 8.0, 22.0, 22.0)
    return image, mask, bbox


def test_binary_mode_produces_white_on_black():
    image, mask, bbox = _fixture()
    crop = extract_symbol(image, mask, bbox, pad=0, mode="binary")
    assert crop.shape == (14, 14, 3)
    assert set(np.unique(crop)).issubset({0, 255})
    # Symbol interior white, outside-mask corners black.
    assert crop[5, 5].tolist() == [255, 255, 255]
    assert crop[0, 0].tolist() == [0, 0, 0]


def test_raw_mode_returns_original_pixels():
    image, mask, bbox = _fixture()
    crop = extract_symbol(image, mask, bbox, pad=0, mode="raw")
    assert crop.shape == (14, 14, 3)
    assert (crop == 120).all()  # mask ignored entirely


def test_masked_rgb_mode_zeroes_background():
    image, mask, bbox = _fixture()
    crop = extract_symbol(image, mask, bbox, pad=0, mode="masked_rgb")
    assert crop[5, 5].tolist() == [120, 120, 120]
    assert crop[0, 0].tolist() == [0, 0, 0]


def test_bbox_clamped_to_image_bounds():
    image, mask, _ = _fixture()
    crop = extract_symbol(image, mask, (-5.0, -5.0, 100.0, 100.0), pad=2, mode="binary")
    assert crop.shape == (40, 40, 3)


def test_unknown_mode_raises():
    image, mask, bbox = _fixture()
    with pytest.raises(ValueError):
        extract_symbol(image, mask, bbox, mode="bogus")
