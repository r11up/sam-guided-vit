import numpy as np

from epigraphnet.config import MorphologyConfig
from epigraphnet.preprocessing.morphology import classify_brightness, morphological_enhance


def _synthetic_tablet(mean_intensity: float, size: int = 128, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=mean_intensity, scale=10.0, size=(size, size)).clip(0, 255)
    gray = noise.astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def test_classify_brightness_groups():
    assert classify_brightness(_synthetic_tablet(200)) == "light"
    assert classify_brightness(_synthetic_tablet(120)) == "moderate"
    assert classify_brightness(_synthetic_tablet(40)) == "dark"


def test_morphological_enhance_uses_group_specific_params():
    config = MorphologyConfig()
    dark_result = morphological_enhance(_synthetic_tablet(40), config)
    light_result = morphological_enhance(_synthetic_tablet(200), config)

    assert dark_result.group == "dark"
    assert dark_result.threshold == 85
    assert dark_result.kernel_size == 7

    assert light_result.group == "light"
    assert light_result.threshold == 180
    assert light_result.kernel_size == 3

    assert dark_result.binary_mask.dtype == np.uint8
    assert set(np.unique(dark_result.binary_mask)).issubset({0, 255})
    assert dark_result.enhanced_gray.shape == (128, 128)
