import numpy as np

from epigraphnet.config import EpigraphNetConfig
from epigraphnet.preprocessing.morphology import morphological_enhance


def test_from_yaml_applies_nested_overrides(tmp_path):
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text(
        """
train:
  epochs: 7
  batch_size: 4
sam2:
  centroid_fallback_px: 33.5
vit:
  num_classes: 99
"""
    )
    cfg = EpigraphNetConfig.from_yaml(yaml_path)
    assert cfg.train.epochs == 7
    assert cfg.train.batch_size == 4
    assert cfg.sam2.centroid_fallback_px == 33.5
    assert cfg.vit.num_classes == 99
    # Untouched fields keep paper defaults.
    assert cfg.train.lr == 1e-4
    assert cfg.sam2.min_component_area == 100


def test_from_yaml_rebuilds_morphology_groups_as_dataclasses(tmp_path):
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text(
        """
morphology:
  groups:
    - name: bright
      mean_intensity_range: [128, 256]
      threshold: 200
      kernel_size: 3
    - name: dim
      mean_intensity_range: [0, 128]
      threshold: 60
      kernel_size: 9
"""
    )
    cfg = EpigraphNetConfig.from_yaml(yaml_path)
    assert len(cfg.morphology.groups) == 2
    assert cfg.morphology.groups[0].name == "bright"
    assert cfg.morphology.groups[1].kernel_size == 9

    # The rebuilt groups must be usable by the morphology pipeline.
    dim_image = np.full((32, 32, 3), 50, dtype=np.uint8)
    result = morphological_enhance(dim_image, cfg.morphology)
    assert result.group == "dim"
    assert result.threshold == 60
    assert result.kernel_size == 9
