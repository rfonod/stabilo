#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

import logging
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from stabilo import Stabilizer
from stabilo.utils import is_box_rotated, xywh2four, xywha2four


@pytest.fixture
def default_stabilizer():
    return Stabilizer(downsample_ratio=1.0, viz=True)


@pytest.fixture
def images():
    cur_frame = cv2.imread('tests/ND_before.jpg')
    ref_frame = cv2.imread('tests/ND_after.jpg')
    return cur_frame, ref_frame


def test_initialization(default_stabilizer):
    assert default_stabilizer.detector_name in default_stabilizer.VALID_DETECTORS
    assert default_stabilizer.matcher_name in default_stabilizer.VALID_MATCHERS
    assert default_stabilizer.filter_type in default_stabilizer.VALID_FILTER_TYPES
    assert default_stabilizer.transformation_type in default_stabilizer.VALID_TRANSFORMATION_TYPES


def test_invalid_detector():
    with pytest.raises(ValueError):
        Stabilizer(detector_name='invalid_detector')


def test_invalid_matcher():
    with pytest.raises(ValueError):
        Stabilizer(matcher_name='invalid_matcher')


def test_invalid_filter_type():
    with pytest.raises(ValueError):
        Stabilizer(filter_type='invalid_filter')


def test_invalid_transformation_type():
    with pytest.raises(ValueError):
        Stabilizer(transformation_type='invalid_transformation')


def test_invalid_ransac_method():
    with pytest.raises(ValueError):
        Stabilizer(ransac_method=999)


def test_ransac_method_names_cover_every_valid_method():
    """The CLI help and the affine error message are built from RANSAC_METHOD_NAMES; keep it in sync."""
    assert set(Stabilizer.RANSAC_METHOD_NAMES) == set(Stabilizer.VALID_RANSAC_METHODS_DICT.values())
    assert Stabilizer.VALID_AFFINE_RANSAC_METHODS <= set(Stabilizer.RANSAC_METHOD_NAMES)


_PROJECTIVE_ONLY_RANSAC_METHODS = sorted(
    set(Stabilizer.VALID_RANSAC_METHODS_DICT.values()) - Stabilizer.VALID_AFFINE_RANSAC_METHODS
)


def test_affine_rejects_default_ransac_method():
    with pytest.raises(ValueError, match='affine'):
        Stabilizer(transformation_type='affine')


@pytest.mark.parametrize('ransac_method', _PROJECTIVE_ONLY_RANSAC_METHODS)
def test_affine_rejects_projective_only_ransac_methods(ransac_method):
    with pytest.raises(ValueError, match='affine'):
        Stabilizer(transformation_type='affine', ransac_method=ransac_method)


@pytest.mark.parametrize('ransac_method', sorted(Stabilizer.VALID_AFFINE_RANSAC_METHODS))
def test_affine_accepts_supported_ransac_methods(ransac_method):
    stab = Stabilizer(transformation_type='affine', ransac_method=ransac_method)
    assert stab.transformer is cv2.estimateAffinePartial2D


@pytest.mark.parametrize('ransac_method', sorted(Stabilizer.VALID_RANSAC_METHODS_DICT.values()))
def test_projective_accepts_every_ransac_method(ransac_method):
    stab = Stabilizer(transformation_type='projective', ransac_method=ransac_method)
    assert stab.transformer is cv2.findHomography


@pytest.mark.parametrize('ransac_method', sorted(Stabilizer.VALID_RANSAC_METHODS_DICT.values()))
def test_affine_ransac_support_matches_opencv(ransac_method):
    """VALID_AFFINE_RANSAC_METHODS must track what cv2.estimateAffinePartial2D actually implements."""
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 500, (60, 1, 2)).astype(np.float32)
    dst = cv2.transform(src, np.array([[0.98, -0.17, 12.0], [0.17, 0.98, -8.0]], dtype=np.float32))
    expected = ransac_method in Stabilizer.VALID_AFFINE_RANSAC_METHODS
    try:
        matrix, _ = cv2.estimateAffinePartial2D(
            src, dst, method=ransac_method, maxIters=2000, confidence=0.999, ransacReprojThreshold=2.0
        )
    except cv2.error:
        assert not expected, f'cv2.estimateAffinePartial2D now rejects ransac_method={ransac_method}'
    else:
        assert expected, f'cv2.estimateAffinePartial2D now supports ransac_method={ransac_method}'
        assert matrix is not None


@pytest.mark.parametrize(
    ('transformation_type', 'ransac_method', 'expected_shape'),
    [('projective', 38, (3, 3)), ('affine', 8, (2, 3))],
)
def test_benchmark_identity_fallback_matches_transformation_shape(
    images, transformation_type, ransac_method, expected_shape
):
    """The benchmark fallback must be a 2x3 identity for affine, or warping/box transform crashes."""
    _, ref_frame = images
    featureless = np.zeros_like(ref_frame)
    boxes = np.array([[100.0, 150.0, 60.0, 40.0]])
    stab = Stabilizer(
        transformation_type=transformation_type,
        ransac_method=ransac_method,
        benchmark=True,
        downsample_ratio=1.0,
    )
    stab.set_ref_frame(ref_frame, boxes)
    stab.stabilize(featureless, boxes)

    matrix = stab.get_cur_trans_matrix()
    assert matrix is not None
    assert matrix.shape == expected_shape
    np.testing.assert_allclose(matrix, np.eye(*expected_shape))
    assert stab.warp_cur_frame().shape == ref_frame.shape
    assert stab.transform_cur_boxes().shape == boxes.shape


def test_benchmark_identity_fallback_is_a_fresh_array(images):
    """Each fallback must be its own array; callers normalize matrices in place."""
    _, ref_frame = images
    featureless = np.zeros_like(ref_frame)
    stab = Stabilizer(benchmark=True, mask_use=False, downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame)

    collected = []
    for _ in range(3):
        stab.stabilize(featureless)
        collected.append(stab.get_cur_trans_matrix())

    assert all(m is not stab.identity_matrix for m in collected)
    assert collected[0] is not collected[1] is not collected[2]
    collected[0][0, 0] = 99.0
    np.testing.assert_allclose(stab.identity_matrix, np.eye(3))
    np.testing.assert_allclose(collected[1], np.eye(3))


def test_rsift_featureless_frame_falls_back(images):
    """RootSIFT on a frame with no keypoints must reach the fallback, not divide None."""
    _, ref_frame = images
    stab = Stabilizer(detector_name='rsift', benchmark=True, mask_use=False, downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame)
    stab.stabilize(np.zeros_like(ref_frame))

    np.testing.assert_allclose(stab.get_cur_trans_matrix(), np.eye(3))


def test_distance_filter_without_matches_returns_empty():
    stab = Stabilizer(filter_type='distance', mask_use=False)
    empty = np.empty((0, 32), dtype=np.uint8)

    assert stab.get_matches(empty, empty) == []


@pytest.mark.parametrize('ransac_method', sorted(Stabilizer.VALID_AFFINE_RANSAC_METHODS))
def test_affine_stabilization_end_to_end(images, ransac_method):
    cur_frame, ref_frame = images
    boxes = np.array([[100.0, 150.0, 60.0, 40.0]])
    stab = Stabilizer(transformation_type='affine', ransac_method=ransac_method, downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame, boxes)
    stab.stabilize(cur_frame, boxes)

    matrix = stab.get_cur_trans_matrix()
    assert matrix is not None
    assert matrix.shape == (2, 3)
    inliers_count = stab.get_cur_inliers_count()
    assert inliers_count is not None and inliers_count > 0
    assert stab.warp_cur_frame().shape == ref_frame.shape
    assert stab.transform_cur_boxes().shape == boxes.shape


def test_invalid_downsample_ratio():
    with pytest.raises(ValueError):
        Stabilizer(downsample_ratio=1.5)


def test_invalid_max_features():
    with pytest.raises(ValueError):
        Stabilizer(max_features=-10)


def test_invalid_ref_multiplier():
    with pytest.raises(ValueError):
        Stabilizer(ref_multiplier=0.5)


def test_invalid_filter_ratio():
    with pytest.raises(ValueError):
        Stabilizer(filter_ratio=1.5)


def test_invalid_ransac_max_iter():
    with pytest.raises(ValueError):
        Stabilizer(ransac_max_iter=-100)


def test_invalid_ransac_epipolar_threshold():
    with pytest.raises(ValueError):
        Stabilizer(ransac_epipolar_threshold=-1.0)


def test_invalid_ransac_confidence():
    with pytest.raises(ValueError):
        Stabilizer(ransac_confidence=1.5)


def _capturing_logger(name):
    messages = []

    class Collector(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger(name)
    logger.handlers = [Collector()]
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    return logger, messages


class TestUnknownArgumentsAreReported:
    """
    A keyword argument that is not a key of cfg/default.yaml has no effect, so
    `ransac_epipolar_treshold=1.0` leaves the threshold at its default; the Stabilizer reports
    it rather than ignoring it in silence.

    It warns rather than raising, and that is the load-bearing part. geo-trax forwards a user's
    configuration block to `Stabilizer(**kwargs)` verbatim and has always been permitted to
    carry keys stabilo does not know; raising would turn a typo in a downstream configuration
    into a crash inside this constructor. Numerical behavior is unchanged either way: the
    unknown key is ignored exactly as before, and every known key keeps its value.
    """

    def test_an_unknown_argument_warns_and_does_not_raise(self):
        logger, messages = _capturing_logger('unknown-argument')
        stab = Stabilizer(logger=logger, nonexistent_option=123)
        assert any('nonexistent_option' in message for message in messages)
        assert not hasattr(stab, 'nonexistent_option')

    def test_a_typo_suggests_the_key_that_was_meant(self):
        logger, messages = _capturing_logger('typo-argument')
        Stabilizer(logger=logger, ransac_epipolar_treshold=1.0)
        warning = ' '.join(messages)
        assert 'ransac_epipolar_treshold' in warning
        assert "did you mean 'ransac_epipolar_threshold'" in warning

    def test_the_typo_is_still_ignored_exactly_as_before(self):
        logger, _ = _capturing_logger('typo-ignored')
        stab = Stabilizer(logger=logger, ransac_epipolar_treshold=1.0)
        assert stab.ransac_epipolar_threshold == 2.0  # the default, not the misspelled request

    def test_valid_arguments_warn_about_nothing(self):
        logger, messages = _capturing_logger('valid-arguments')
        Stabilizer(logger=logger, detector_name='sift', downsample_ratio=1.0, max_features=500)
        assert not any('unknown' in message.lower() for message in messages)

    def test_logger_is_not_reported_as_unknown(self):
        logger, messages = _capturing_logger('logger-argument')
        Stabilizer(logger=logger)
        assert not any('logger' in message for message in messages)


def test_configurable_keys_are_exactly_the_configuration_file():
    keys = yaml.safe_load(Path('stabilo/cfg/default.yaml').read_text())
    assert Stabilizer.configurable_keys() == frozenset(keys)
    assert 'logger' not in Stabilizer.configurable_keys()


def test_invalid_ransac_threshold_space():
    with pytest.raises(ValueError, match='ransac_threshold_space'):
        Stabilizer(ransac_threshold_space='downsampled')


@pytest.mark.parametrize('threshold_space', Stabilizer.VALID_RANSAC_THRESHOLD_SPACES)
def test_threshold_spaces_agree_at_full_resolution(threshold_space):
    """At downsample_ratio 1.0 there is no rescaling, so the two conventions coincide."""
    stab = Stabilizer(downsample_ratio=1.0, ransac_epipolar_threshold=2.0, ransac_threshold_space=threshold_space)
    assert stab.get_ransac_reproj_threshold() == pytest.approx(2.0)


@pytest.mark.parametrize('downsample_ratio', [0.18, 0.25, 0.5, 0.75])
def test_threshold_spaces_differ_by_exactly_the_downsample_ratio(downsample_ratio):
    """'processed' converts to the estimator's full-resolution units; 'full' (the default) does not."""
    kwargs = {'downsample_ratio': downsample_ratio, 'ransac_epipolar_threshold': 2.0}

    default = Stabilizer(**kwargs)
    full = Stabilizer(**kwargs, ransac_threshold_space='full')
    processed = Stabilizer(**kwargs, ransac_threshold_space='processed')

    assert default.ransac_threshold_space == 'full'
    assert default.get_ransac_reproj_threshold() == full.get_ransac_reproj_threshold() == pytest.approx(2.0)
    assert processed.get_ransac_reproj_threshold() == pytest.approx(2.0 / downsample_ratio)


@pytest.mark.parametrize(
    ('threshold_space', 'expected'),
    [('full', 2.0), ('processed', 8.0)],
)
def test_the_estimator_receives_the_converted_threshold(images, threshold_space, expected):
    """The conversion must reach cv2.findHomography, not merely the getter."""
    cur_frame, ref_frame = images
    stab = Stabilizer(downsample_ratio=0.25, ransac_epipolar_threshold=2.0, ransac_threshold_space=threshold_space)

    seen = []
    transformer = stab.transformer

    def recording_transformer(*args, **kwargs):
        seen.append(kwargs['ransacReprojThreshold'])
        return transformer(*args, **kwargs)

    stab.transformer = recording_transformer

    stab.set_ref_frame(ref_frame)
    stab.stabilize(cur_frame)

    assert seen == [pytest.approx(expected)]


def test_set_ref_frame(default_stabilizer, images):
    _, ref_frame = images
    default_stabilizer.set_ref_frame(ref_frame)
    assert default_stabilizer.ref_frame is not None


def test_frame_set(default_stabilizer, images):
    cur_frame, ref_frame = images
    default_stabilizer.set_ref_frame(ref_frame)
    default_stabilizer.stabilize(cur_frame)
    assert default_stabilizer.cur_frame is not None
    assert default_stabilizer.ref_frame is not None
    assert default_stabilizer.cur_frame_gray is not None
    assert default_stabilizer.ref_frame_gray is not None


def test_stabilize(default_stabilizer, images):
    cur_frame, ref_frame = images
    default_stabilizer.set_ref_frame(ref_frame)
    default_stabilizer.stabilize(cur_frame)
    assert default_stabilizer.cur_trans_matrix is not None
    assert default_stabilizer.trans_matrix_last_known is not None
    assert default_stabilizer.cur_kpts is not None
    assert default_stabilizer.ref_kpts is not None
    assert default_stabilizer.cur_desc is not None
    assert default_stabilizer.ref_desc is not None


def test_stabilize_with_boxes(default_stabilizer, images):
    cur_frame, ref_frame = images
    ref_boxes = np.array([[100, 140, 20, 30], [350, 840, 20, 60]])
    cur_boxes = np.array([[320, 240, 30, 10], [450, 140, 10, 40]])
    default_stabilizer.set_ref_frame(ref_frame, ref_boxes)
    default_stabilizer.stabilize(cur_frame, cur_boxes)
    transformed_boxes = default_stabilizer.transform_cur_boxes()
    assert transformed_boxes is not None
    assert transformed_boxes.shape == cur_boxes.shape


def test_warp_cur_frame(default_stabilizer, images):
    cur_frame, ref_frame = images
    default_stabilizer.set_ref_frame(ref_frame)
    default_stabilizer.stabilize(cur_frame)
    warped_frame = default_stabilizer.warp_cur_frame()
    assert warped_frame is not None
    assert warped_frame.shape == cur_frame.shape


def test_create_binary_mask(default_stabilizer, images):
    _, ref_frame = images
    boxes = np.array([[20, 40, 10, 20], [120, 340, 20, 15]])
    default_stabilizer.set_ref_frame(ref_frame, boxes)
    mask = default_stabilizer.create_binary_mask(boxes, 'xywh')
    assert mask is not None
    assert mask.shape == (ref_frame.shape[0], ref_frame.shape[1])


@pytest.mark.parametrize(
    'box_format, box',
    [
        ('xywh', [-100, 200, 50, 40]),  # wholly left of the frame
        ('xywh', [200, -100, 50, 40]),  # wholly above
        ('xywh', [-100, -100, 50, 40]),  # above and to the left
        ('four', [-125, 180, -75, 180, -75, 220, -125, 220]),  # axis-aligned, wholly left
        ('four', [180, -125, 220, -125, 220, -75, 180, -75]),  # axis-aligned, wholly above
    ],
)
def test_create_binary_mask_box_outside_frame_excludes_nothing(default_stabilizer, images, box_format, box):
    _, ref_frame = images
    default_stabilizer.set_ref_frame(ref_frame)
    mask = default_stabilizer.create_binary_mask(np.array([box], dtype=float), box_format)
    assert (mask == 255).all()


def test_create_binary_mask_box_across_the_edge_excludes_only_its_visible_part(images):
    _, ref_frame = images
    stab = Stabilizer(downsample_ratio=1.0, mask_margin_ratio=0.0)
    stab.set_ref_frame(ref_frame)
    # x spans [-20.5, 20.5] and y spans [89.8, 110.8]; corners are truncated to (-20, 89) and (20, 110)
    expected = np.full(ref_frame.shape[:2], 255, dtype=np.uint8)
    expected[89:110, 0:20] = 0
    box = [0.0, 100.3, 41.0, 21.0]
    np.testing.assert_array_equal(stab.create_binary_mask(np.array([box]), 'xywh'), expected)
    np.testing.assert_array_equal(stab.create_binary_mask(xywh2four(np.array([box])), 'four'), expected)


@pytest.mark.parametrize(
    'box_format, valid, broken',
    [
        ('xywh', [100, 100, 40, 40], [np.nan, 100, 40, 40]),
        ('xywh', [100, 100, 40, 40], [100, 100, np.inf, 40]),
        ('xywha', [100, 100, 40, 40, 30], [100, 100, 40, np.nan, 30]),
        ('four', [80, 80, 120, 80, 120, 120, 80, 120], [80, 80, np.nan, 80, 120, 120, 80, 120]),
        ('four', [90, 80, 120, 90, 110, 120, 80, 110], [90, 80, 120, 90, 110, -np.inf, 80, 110]),
        ('polygon', [80, 80, 120, 80, 100, 120], [80, 80, 120, np.nan, 100, 120]),
        ('circle', [100, 100, 20], [100, np.nan, 20]),
    ],
)
def test_create_binary_mask_skips_non_finite_boxes(images, box_format, valid, broken):
    _, ref_frame = images
    logger, messages = _capturing_logger(f'non-finite-{box_format}')
    stab = Stabilizer(downsample_ratio=1.0, logger=logger)
    stab.set_ref_frame(ref_frame)
    mask = stab.create_binary_mask(np.array([valid, broken], dtype=float), box_format)
    np.testing.assert_array_equal(mask, stab.create_binary_mask(np.array([valid], dtype=float), box_format))
    assert any('non-finite' in message for message in messages)


def test_stabilize_survives_a_non_finite_box(images):
    cur_frame, ref_frame = images
    boxes = np.array([[100.0, 150.0, 60.0, 40.0], [np.nan, np.nan, np.nan, np.nan]])
    stab = Stabilizer(downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame, boxes)
    stab.stabilize(cur_frame, boxes)
    assert stab.get_cur_trans_matrix() is not None


@pytest.mark.parametrize(
    'box_format, box',
    [
        ('four', [362 - 3e9, 251, 362, 251 - 3e9, 362 + 3e9, 251, 362, 251 + 3e9]),  # diamond around the frame
        ('xywha', [362, 251, 6e9, 6e9, 45]),
        ('polygon', [362 - 3e9, 251, 362, 251 - 3e9, 362 + 3e9, 251]),  # triangle over the frame
    ],
)
def test_create_binary_mask_huge_region_covering_the_frame_excludes_all_of_it(images, box_format, box):
    _, ref_frame = images
    stab = Stabilizer(downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame)
    assert (stab.create_binary_mask(np.array([box]), box_format) == 0).all()


@pytest.mark.parametrize(
    'box_format, box',
    [
        ('four', [3e9, 100, 3e9 + 50, 120, 3e9 + 30, 170, 3e9 - 20, 150]),
        ('xywha', [-3e9, 100, 50, 40, 30]),
        ('polygon', [100, 3e9, 150, 3e9, 125, 3e9 + 40]),
        ('circle', [3e9, 3e9, 20]),
        ('circle', [-3e9, 100, 20]),
    ],
)
def test_create_binary_mask_region_far_outside_the_frame_excludes_nothing(images, box_format, box):
    _, ref_frame = images
    stab = Stabilizer(downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame)
    assert (stab.create_binary_mask(np.array([box]), box_format) == 255).all()


def test_create_binary_mask_clipping_keeps_the_visible_part_of_a_huge_polygon(images):
    _, ref_frame = images
    stab = Stabilizer(downsample_ratio=1.0, mask_margin_ratio=0.0)
    stab.set_ref_frame(ref_frame)
    # The same triangle under y = x / 2, once with vertices past the int32 range and once without.
    # Clamping (or saturating) the far vertices would bend the hypotenuse to y = x.
    huge = stab.create_binary_mask(np.array([[0, 0, 6e9, 0, 6e9, 3e9]]), 'polygon')
    small = stab.create_binary_mask(np.array([[0, 0, 2000, 0, 2000, 1000]]), 'polygon')
    np.testing.assert_array_equal(huge, small)
    assert 0 < (huge == 0).sum() < huge.size


def _legacy_rectangle_mask(stab, boxes):
    """The pre-1.4.4 xywh mask: the end index was clipped only against the far edge."""
    mask = np.full((stab.h, stab.w), 255, dtype=np.uint8)
    for xc, yc, width, height in boxes:
        wb = width + width * stab.mask_margin_ratio
        hb = height + height * stab.mask_margin_ratio
        x1, y1, x2, y2 = int(xc - wb / 2), int(yc - hb / 2), int(xc + wb / 2), int(yc + hb / 2)
        mask[max(0, y1) : min(stab.h, y2), max(0, x1) : min(stab.w, x2)] = 0
    return mask


def _masked_homography(images, ref_boxes, cur_boxes, mask_fn=None):
    cur_frame, ref_frame = images
    stab = Stabilizer(downsample_ratio=1.0)
    if mask_fn is not None:
        stab.create_binary_mask = lambda boxes, box_format: mask_fn(stab, boxes)
    stab.set_ref_frame(ref_frame, ref_boxes)
    stab.stabilize(cur_frame, cur_boxes)
    return stab.get_cur_trans_matrix()


def test_in_frame_box_masks_keep_the_previous_homography(images):
    ref_boxes = np.array([[100.4, 140.7, 41.3, 80.9], [350.5, 300.2, 119.6, 40.1], [600.9, 420.3, 80.2, 79.7]])
    cur_boxes = np.array([[320.2, 240.8, 80.5, 40.4], [450.7, 140.1, 39.9, 120.3], [150.6, 400.4, 120.8, 80.6]])
    stab = Stabilizer(downsample_ratio=1.0)
    stab.set_ref_frame(images[1])
    for boxes in (ref_boxes, cur_boxes):
        np.testing.assert_array_equal(stab.create_binary_mask(boxes, 'xywh'), _legacy_rectangle_mask(stab, boxes))

    np.testing.assert_array_equal(
        _masked_homography(images, ref_boxes, cur_boxes),
        _masked_homography(images, ref_boxes, cur_boxes, mask_fn=_legacy_rectangle_mask),
    )


def test_out_of_frame_box_masks_give_the_unmasked_homography(images):
    boxes = np.array([[-100.0, 200.0, 50.0, 40.0], [200.0, -100.0, 50.0, 40.0]])
    unmasked = _masked_homography(images, None, None)
    np.testing.assert_array_equal(_masked_homography(images, boxes, boxes), unmasked)
    # Before 1.4.4 these boxes excluded nearly the whole frame and moved the estimate.
    assert not np.array_equal(_masked_homography(images, boxes, boxes, mask_fn=_legacy_rectangle_mask), unmasked)


def test_get_basic_info(default_stabilizer):
    info = default_stabilizer.get_basic_info()
    assert isinstance(info, dict)
    assert 'detector_name' in info
    assert 'matcher_name' in info
    assert 'filter_type' in info
    assert 'transformation_type' in info
    assert 'clahe' in info
    assert 'mask_use' in info


def test_create_binary_mask_xywha(default_stabilizer, images):
    """Test creating masks from oriented bounding boxes in xywha format"""
    _, ref_frame = images
    # Create oriented boxes: [xc, yc, width, height, angle_degrees]
    boxes_xywha = np.array(
        [
            [100, 100, 50, 30, 45],  # Rotated 45 degrees
            [300, 200, 40, 60, 90],  # Rotated 90 degrees
            [200, 300, 30, 30, 0],  # No rotation
        ]
    )
    default_stabilizer.set_ref_frame(ref_frame)
    mask = default_stabilizer.create_binary_mask(boxes_xywha, 'xywha')
    assert mask is not None
    assert mask.shape == (ref_frame.shape[0], ref_frame.shape[1])
    assert mask.dtype == np.uint8
    # Check that mask has excluded regions (0 values)
    assert np.min(mask) == 0
    assert np.max(mask) == 255


def test_create_binary_mask_rotated_four(default_stabilizer, images):
    """Test creating masks from rotated boxes in four-point format"""
    _, ref_frame = images
    # Create a rotated box using four corner points (45-degree rotation)
    xc, yc, w, h, angle = 150, 150, 60, 40, 45
    angle_rad = np.deg2rad(angle)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

    # Calculate rotated corners
    dx = [-w / 2, w / 2, w / 2, -w / 2]
    dy = [-h / 2, -h / 2, h / 2, h / 2]
    x_pts = [xc + dx[i] * cos_a - dy[i] * sin_a for i in range(4)]
    y_pts = [yc + dx[i] * sin_a + dy[i] * cos_a for i in range(4)]

    boxes_four = np.array([[x_pts[0], y_pts[0], x_pts[1], y_pts[1], x_pts[2], y_pts[2], x_pts[3], y_pts[3]]])

    default_stabilizer.set_ref_frame(ref_frame)
    mask = default_stabilizer.create_binary_mask(boxes_four, 'four')
    assert mask is not None
    assert mask.shape == (ref_frame.shape[0], ref_frame.shape[1])
    # Check that mask has excluded regions
    assert np.min(mask) == 0
    assert np.max(mask) == 255


def test_transform_boxes_xywha(default_stabilizer, images):
    """Test transforming oriented bounding boxes"""
    cur_frame, ref_frame = images
    # Create oriented boxes in xywha format
    boxes_xywha = np.array([[100, 100, 50, 30, 30], [200, 150, 40, 60, 60]])

    default_stabilizer.set_ref_frame(ref_frame)
    default_stabilizer.stabilize(cur_frame)

    # Transform boxes from xywha to four format
    transformed = default_stabilizer.transform_boxes(
        boxes_xywha, default_stabilizer.cur_trans_matrix, in_box_format='xywha', out_box_format='four'
    )

    assert transformed is not None
    assert transformed.shape == (2, 8)  # 2 boxes, 8 coordinates each


def test_is_box_rotated_utility():
    """Test the is_box_rotated utility function"""
    # Axis-aligned box
    box_aligned = np.array([10, 10, 50, 10, 50, 40, 10, 40])
    assert not is_box_rotated(box_aligned)

    # Rotated box (45 degrees)
    xc, yc, w, h = 100, 100, 60, 40
    angle = np.deg2rad(45)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    dx = [-w / 2, w / 2, w / 2, -w / 2]
    dy = [-h / 2, -h / 2, h / 2, h / 2]
    x_pts = [xc + dx[i] * cos_a - dy[i] * sin_a for i in range(4)]
    y_pts = [yc + dx[i] * sin_a + dy[i] * cos_a for i in range(4)]
    box_rotated = np.array([x_pts[0], y_pts[0], x_pts[1], y_pts[1], x_pts[2], y_pts[2], x_pts[3], y_pts[3]])
    assert is_box_rotated(box_rotated)


def test_xywha2four_conversion():
    """Test conversion from xywha to four-point format"""
    # Test with axis-aligned box (0 degrees)
    boxes_xywha = np.array([[100, 100, 60, 40, 0]])
    boxes_four = xywha2four(boxes_xywha)
    assert boxes_four.shape == (1, 8)

    # Expected corners for axis-aligned box
    expected = np.array([[70, 80, 130, 80, 130, 120, 70, 120]])
    np.testing.assert_array_almost_equal(boxes_four, expected, decimal=1)

    # Test with 90-degree rotation
    boxes_xywha_90 = np.array([[100, 100, 60, 40, 90]])
    boxes_four_90 = xywha2four(boxes_xywha_90)
    assert boxes_four_90.shape == (1, 8)
    # After 90-degree rotation, width and height swap
    # The corners should represent a rotated rectangle


def test_stabilize_with_obb_masks(default_stabilizer, images):
    """Test stabilization with oriented bounding box masks"""
    cur_frame, ref_frame = images
    # Use oriented boxes as exclusion masks
    ref_boxes_xywha = np.array([[100, 140, 30, 20, 30]])
    cur_boxes_xywha = np.array([[320, 240, 40, 25, 45]])

    default_stabilizer.set_ref_frame(ref_frame, ref_boxes_xywha, box_format='xywha')
    default_stabilizer.stabilize(cur_frame, cur_boxes_xywha, box_format='xywha')

    assert default_stabilizer.cur_trans_matrix is not None
    assert default_stabilizer.ref_kpts is not None
    assert default_stabilizer.cur_kpts is not None


def test_create_binary_mask_polygon_flattened(default_stabilizer, images):
    _, ref_frame = images
    polygon_boxes = np.array(
        [
            [60, 60, 120, 60, 120, 120, 60, 120],
            [200, 200, 260, 210, 240, 270, 190, 260],
        ]
    )

    default_stabilizer.set_ref_frame(ref_frame)
    mask = default_stabilizer.create_binary_mask(polygon_boxes, 'polygon')

    assert mask is not None
    assert mask.shape == (ref_frame.shape[0], ref_frame.shape[1])
    assert mask.dtype == np.uint8
    assert np.min(mask) == 0
    assert np.max(mask) == 255


def test_create_binary_mask_polygon_xy_pairs(default_stabilizer, images):
    _, ref_frame = images
    polygon_xy_pairs = np.array(
        [
            [[100, 100], [140, 100], [140, 140], [100, 140]],
            [[300, 300], [340, 310], [320, 360], [280, 350]],
        ],
        dtype=np.float32,
    )

    default_stabilizer.set_ref_frame(ref_frame)
    mask = default_stabilizer.create_binary_mask(polygon_xy_pairs, 'polygon')

    assert mask is not None
    assert mask.shape == (ref_frame.shape[0], ref_frame.shape[1])
    assert mask.dtype == np.uint8
    assert np.min(mask) == 0
    assert np.max(mask) == 255


def test_create_binary_mask_circle(default_stabilizer, images):
    _, ref_frame = images
    circle_masks = np.array(
        [
            [120, 120, 25],
            [360, 240, 40],
        ]
    )

    default_stabilizer.set_ref_frame(ref_frame)
    mask = default_stabilizer.create_binary_mask(circle_masks, 'circle')

    assert mask is not None
    assert mask.shape == (ref_frame.shape[0], ref_frame.shape[1])
    assert mask.dtype == np.uint8
    assert np.min(mask) == 0
    assert np.max(mask) == 255


# ---------------------------------------------------------------------------
# Exact reproduction of an external hand-rolled SIFT -> RootSIFT -> BFMatcher
# (knn, k=2) -> Lowe ratio -> findHomography routine (used by geo-trax).
# ---------------------------------------------------------------------------

# Shared parameters between the reference routine and the mirrored Stabilizer.
_REPRO_MAX_FEATURES = 2000
_REPRO_FILTER_RATIO = 0.75
_REPRO_RSIFT_EPS = 1e-8
_REPRO_RANSAC_METHOD = cv2.USAC_MAGSAC  # 38 - MAGSAC++
_REPRO_RANSAC_CONFIDENCE = 0.999
_REPRO_RANSAC_THRESHOLD = 3.0
_REPRO_RANSAC_MAX_ITER = 10000


def _reference_homography(img_src, img_dst):
    """
    Reference hand-rolled registration routine. Returns H such that dst_pts ~ H . src_pts.
    """
    img_src_gray = cv2.cvtColor(img_src, cv2.COLOR_BGR2GRAY)
    img_dst_gray = cv2.cvtColor(img_dst, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(_REPRO_MAX_FEATURES, enable_precise_upscale=True)  # one instance, both images
    kpt_src, desc_src = sift.detectAndCompute(img_src_gray, None)
    kpt_dst, desc_dst = sift.detectAndCompute(img_dst_gray, None)

    # RootSIFT (L1-normalize then sqrt) -- genuinely written back to each descriptor array
    desc_src = desc_src / (desc_src.sum(axis=1, keepdims=True) + _REPRO_RSIFT_EPS)
    desc_src = np.sqrt(desc_src)
    desc_dst = desc_dst / (desc_dst.sum(axis=1, keepdims=True) + _REPRO_RSIFT_EPS)
    desc_dst = np.sqrt(desc_dst)

    bf = cv2.BFMatcher()  # NORM_L2, crossCheck=False
    matches = bf.knnMatch(desc_src, desc_dst, k=2)  # query = SOURCE descriptors
    good = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < _REPRO_FILTER_RATIO * n.distance:
                good.append(m)

    pts_src = np.float32([kpt_src[m.queryIdx].pt for m in good]).reshape(-1, 2)
    pts_dst = np.float32([kpt_dst[m.trainIdx].pt for m in good]).reshape(-1, 2)

    H, _ = cv2.findHomography(
        pts_src,
        pts_dst,
        method=_REPRO_RANSAC_METHOD,
        confidence=_REPRO_RANSAC_CONFIDENCE,
        ransacReprojThreshold=_REPRO_RANSAC_THRESHOLD,
        maxIters=_REPRO_RANSAC_MAX_ITER,
    )
    return H


def _mirror_stabilizer():
    """Build a Stabilizer configured to mirror the reference routine exactly."""
    return Stabilizer(
        detector_name='rsift',
        matcher_name='bf',
        filter_type='ratio',
        transformation_type='projective',
        clahe=False,
        mask_use=False,
        downsample_ratio=1.0,
        max_features=_REPRO_MAX_FEATURES,
        ref_multiplier=1.0,
        filter_ratio=_REPRO_FILTER_RATIO,
        rsift_eps=_REPRO_RSIFT_EPS,
        sift_enable_precise_upscale=True,
        match_query_frame='current',
        ransac_method=_REPRO_RANSAC_METHOD,
        ransac_confidence=_REPRO_RANSAC_CONFIDENCE,
        ransac_epipolar_threshold=_REPRO_RANSAC_THRESHOLD,
        ransac_max_iter=_REPRO_RANSAC_MAX_ITER,
    )


def test_exact_reproduction_of_reference_routine(images):
    img_src, img_dst = images  # ND_before as source, ND_after as destination

    H_ref = _reference_homography(img_src, img_dst)
    assert H_ref is not None

    stab = _mirror_stabilizer()
    stab.set_ref_frame(img_dst)  # destination is the reference frame
    stab.stabilize(img_src)  # source is the current frame
    H_stab = stab.get_cur_trans_matrix()

    assert H_stab is not None
    # H maps src -> dst, identical to the reference routine, bit-for-bit.
    np.testing.assert_allclose(H_stab, H_ref, atol=0, rtol=0)


def test_default_path_backward_compatible(images):
    """The new options at their documented defaults must be exact no-ops."""
    cur_frame, ref_frame = images

    stab_implicit = Stabilizer(downsample_ratio=1.0)
    stab_implicit.set_ref_frame(ref_frame)
    stab_implicit.stabilize(cur_frame)

    stab_explicit = Stabilizer(
        downsample_ratio=1.0,
        sift_enable_precise_upscale=False,
        rsift_eps=1e-8,
        match_query_frame='reference',
    )
    stab_explicit.set_ref_frame(ref_frame)
    stab_explicit.stabilize(cur_frame)

    np.testing.assert_array_equal(stab_implicit.get_cur_trans_matrix(), stab_explicit.get_cur_trans_matrix())


def test_invalid_match_query_frame():
    with pytest.raises(ValueError):
        Stabilizer(match_query_frame='invalid')


def test_match_quality_getters(images):
    """Inlier count, match count, and keypoint counts are available without viz mode."""
    cur_frame, ref_frame = images
    stab = Stabilizer(downsample_ratio=1.0, viz=False)
    stab.set_ref_frame(ref_frame)

    assert stab.get_cur_num_matches() is None

    stab.stabilize(cur_frame)

    inliers_count = stab.get_cur_inliers_count()
    assert isinstance(inliers_count, int)

    num_matches = stab.get_cur_num_matches()
    assert isinstance(num_matches, int)
    assert num_matches == len(stab.cur_inliers)
    assert num_matches >= inliers_count

    num_ref_kpts, num_cur_kpts = stab.get_cur_num_keypoints()
    assert isinstance(num_ref_kpts, int)
    assert isinstance(num_cur_kpts, int)


@pytest.mark.parametrize('viz', [False, True])
@pytest.mark.parametrize('downsample_ratio', [1.0, 0.5])
def test_cur_matches_are_the_estimators_full_resolution_correspondences(images, downsample_ratio, viz):
    """get_cur_matches() returns the estimator's matches and mask, in full-resolution pixels."""
    cur_frame, ref_frame = images
    stab = Stabilizer(downsample_ratio=downsample_ratio, mask_use=False, viz=viz)
    stab.set_ref_frame(ref_frame)
    assert stab.get_cur_matches() is None

    stab.stabilize(cur_frame)
    cur_pts, ref_pts, inlier_mask = stab.get_cur_matches()

    assert cur_pts.dtype == ref_pts.dtype == np.float32
    assert inlier_mask.dtype == bool
    assert cur_pts.shape == ref_pts.shape == (stab.get_cur_num_matches(), 2)
    assert inlier_mask.shape == (stab.get_cur_num_matches(),)
    assert inlier_mask.sum() == stab.get_cur_inliers_count()

    h, w = cur_frame.shape[:2]
    assert cur_pts[:, 0].max() > w / 2 and cur_pts[:, 1].max() > h / 2
    matrix = stab.get_cur_trans_matrix()
    mapped = cv2.perspectiveTransform(cur_pts[inlier_mask].reshape(-1, 1, 2), matrix).reshape(-1, 2)
    residuals = np.linalg.norm(mapped - ref_pts[inlier_mask], axis=1)
    assert np.median(residuals) < stab.get_ransac_reproj_threshold()

    stab.set_ref_frame(ref_frame)
    again = stab.get_cur_matches()
    np.testing.assert_array_equal(again[0], cur_pts)
    np.testing.assert_array_equal(again[1], ref_pts)


def test_cur_matches_are_copies(images):
    cur_frame, ref_frame = images
    stab = Stabilizer(downsample_ratio=1.0, mask_use=False)
    stab.set_ref_frame(ref_frame)
    stab.stabilize(cur_frame)

    cur_pts, ref_pts, inlier_mask = stab.get_cur_matches()
    cur_pts[:] = -1.0
    ref_pts[:] = -1.0
    inlier_mask[:] = False

    fresh_cur, fresh_ref, fresh_mask = stab.get_cur_matches()
    assert (fresh_cur >= 0).all() and (fresh_ref >= 0).all()
    assert fresh_mask.sum() == stab.get_cur_inliers_count()


@pytest.mark.parametrize('benchmark', [False, True])
def test_cur_matches_are_none_after_a_failed_estimation(images, benchmark):
    """A fallback matrix (last known, or the identity) is never paired with points."""
    cur_frame, ref_frame = images
    stab = Stabilizer(benchmark=benchmark, mask_use=False, downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame)
    stab.stabilize(cur_frame)
    assert stab.get_cur_matches() is not None

    stab.stabilize(np.zeros_like(cur_frame))

    assert stab.get_cur_inliers_count() is None
    assert stab.get_cur_matches() is None


@pytest.mark.parametrize('downsample_ratio', [1.0, 0.5])
@pytest.mark.parametrize('detector_name', ['rsift', 'orb'])
def test_features_are_the_matchers_full_resolution_inputs(images, detector_name, downsample_ratio):
    """get_ref/cur_features() return the descriptors the matcher compares, at full-resolution positions."""
    cur_frame, ref_frame = images
    stab = Stabilizer(detector_name=detector_name, downsample_ratio=downsample_ratio, mask_use=False)
    assert stab.get_ref_features() is None
    stab.set_ref_frame(ref_frame)
    assert stab.get_cur_features() is None
    stab.stabilize(cur_frame)

    ref_pts, ref_desc = stab.get_ref_features()
    cur_pts, cur_desc = stab.get_cur_features()
    n_ref, n_cur = stab.get_cur_num_keypoints()
    assert ref_pts.dtype == cur_pts.dtype == np.float32
    assert ref_pts.shape == (n_ref, 2) and ref_desc.shape[0] == n_ref
    assert cur_pts.shape == (n_cur, 2) and cur_desc.shape[0] == n_cur
    assert ref_desc.dtype == (np.uint8 if detector_name == 'orb' else np.float32)
    np.testing.assert_array_equal(ref_desc, stab.ref_desc)

    h, w = ref_frame.shape[:2]
    assert ref_pts[:, 0].max() > w / 2 and ref_pts[:, 1].max() > h / 2

    matched_cur, matched_ref, _ = stab.get_cur_matches()
    assert np.isin(matched_ref.view(np.complex64), ref_pts.view(np.complex64)).all()
    assert np.isin(matched_cur.view(np.complex64), cur_pts.view(np.complex64)).all()

    ref_desc[:] = 0
    assert stab.get_ref_features()[1].any()


def test_features_exclude_masked_keypoints(images):
    _, ref_frame = images
    h, w = ref_frame.shape[:2]
    stab = Stabilizer(detector_name='orb', downsample_ratio=1.0, mask_use=True, mask_margin_ratio=0.0)
    stab.set_ref_frame(ref_frame, np.array([[w / 4, h / 2, w / 2, h]]), box_format='xywh')

    pts, _ = stab.get_ref_features()
    assert not (pts[:, 0] < w / 2 - 1).any()


def test_cur_matches_affine(images):
    cur_frame, ref_frame = images
    stab = Stabilizer(transformation_type='affine', ransac_method=cv2.RANSAC, mask_use=False, downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame)
    stab.stabilize(cur_frame)

    cur_pts, ref_pts, inlier_mask = stab.get_cur_matches()
    assert len(cur_pts) == len(ref_pts) == len(inlier_mask) == stab.get_cur_num_matches()
    assert inlier_mask.sum() == stab.get_cur_inliers_count()


# ---------------------------------------------------------------------------
# CUDA GPU path tests. Skipped unless a CUDA-enabled OpenCV build with a
# visible device is available -- see docs/cuda.md for building one.
# ---------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(
    cv2.cuda.getCudaEnabledDeviceCount() == 0,
    reason="No CUDA-enabled OpenCV build / device available",
)


@requires_cuda
@pytest.mark.parametrize('detector_name', sorted(Stabilizer.VALID_GPU_DETECTORS))
def test_gpu_stabilize(detector_name, images):
    """Each GPU-supported detector should produce a transformation matrix under gpu=True."""
    cur_frame, ref_frame = images
    stab = Stabilizer(detector_name=detector_name, gpu=True, downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame)
    stab.stabilize(cur_frame)
    assert stab.cur_trans_matrix is not None


@pytest.mark.parametrize('detector_name', sorted(set(Stabilizer.VALID_DETECTORS) - Stabilizer.VALID_GPU_DETECTORS))
def test_gpu_unsupported_detector_raises(detector_name):
    """Detectors without a CUDA implementation should fail validation, not raise AttributeError."""
    with pytest.raises(ValueError, match=detector_name):
        Stabilizer(detector_name=detector_name, gpu=True)


@pytest.mark.parametrize('detector_name', ['brisk', 'kaze', 'akaze'])
def test_missing_opencv_binding_raises_clear_error(monkeypatch, detector_name):
    """OpenCV >= 5.0 dropped BRISK/KAZE/AKAZE bindings; this should fail validation, not raise AttributeError."""
    monkeypatch.delattr(cv2, f'{detector_name.upper()}_create')
    with pytest.raises(ValueError, match=detector_name.upper()):
        Stabilizer(detector_name=detector_name)


THRESHOLD_DETECTORS = {'brisk': cv2.BRISK_create, 'kaze': cv2.KAZE_create, 'akaze': cv2.AKAZE_create}


@pytest.mark.parametrize('detector_name', sorted(THRESHOLD_DETECTORS))
@pytest.mark.parametrize('downsample_ratio', [1.0, 0.5])
def test_threshold_detectors_keep_at_most_max_features(images, detector_name, downsample_ratio):
    """BRISK/KAZE/AKAZE are capped at max_features (current) and ref_multiplier x max_features (reference)."""
    _, ref_frame = images
    stab = Stabilizer(
        detector_name=detector_name, max_features=100, ref_multiplier=2.0, downsample_ratio=downsample_ratio
    )
    stab.set_ref_frame(ref_frame)
    stab.stabilize(ref_frame)
    assert len(stab.ref_kpts) == 200
    assert len(stab.cur_kpts) == 100
    assert stab.ref_desc.shape[0] == 200 and stab.cur_desc.shape[0] == 100


@pytest.mark.parametrize('detector_name', sorted(THRESHOLD_DETECTORS))
def test_threshold_detectors_keep_the_strongest_keypoints(images, detector_name):
    """The kept keypoints and descriptors are the uncapped detector's strongest, unchanged."""
    _, ref_frame = images
    gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
    all_kpts, all_desc = THRESHOLD_DETECTORS[detector_name]().detectAndCompute(gray, None)
    stab = Stabilizer(detector_name=detector_name, max_features=150, downsample_ratio=1.0, clahe=False)
    kpts, desc, _ = stab.get_features_and_descriptors(ref_frame)
    response = np.array([kpt.response for kpt in all_kpts])
    kept = np.sort(np.argsort(-response, kind='stable')[:150])
    assert [kpt.pt for kpt in kpts] == [all_kpts[i].pt for i in kept]
    np.testing.assert_array_equal(desc, all_desc[kept])
    assert min(kpt.response for kpt in kpts) >= np.delete(response, kept).max()


@pytest.mark.parametrize('detector_name', sorted(THRESHOLD_DETECTORS))
def test_threshold_detectors_keep_everything_below_the_cap(images, detector_name):
    """A cap above the detected count keeps every keypoint, at the configured threshold."""
    _, ref_frame = images
    gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
    detected = len(THRESHOLD_DETECTORS[detector_name]().detect(gray, None))
    stab = Stabilizer(detector_name=detector_name, max_features=10 * detected, downsample_ratio=1.0, clahe=False)
    kpts, _, _ = stab.get_features_and_descriptors(ref_frame)
    assert 0.95 * detected <= len(kpts) <= detected


@requires_cuda
def test_gpu_warp_cur_frame(images):
    cur_frame, ref_frame = images
    stab = Stabilizer(gpu=True, downsample_ratio=1.0)
    stab.set_ref_frame(ref_frame)
    stab.stabilize(cur_frame)
    warped_frame = stab.warp_cur_frame()
    assert warped_frame is not None
    assert warped_frame.shape == cur_frame.shape


@requires_cuda
def test_gpu_vs_cpu_produce_comparable_results(images):
    """Sanity check that the GPU path isn't silently broken (e.g. wrong keypoints).

    Not a bit-exact comparison -- CUDA detector internals can order/round differently
    from their CPU counterparts, so only a broad inlier-count sanity bound is checked.
    """
    cur_frame, ref_frame = images

    stab_cpu = Stabilizer(gpu=False, downsample_ratio=1.0)
    stab_cpu.set_ref_frame(ref_frame)
    stab_cpu.stabilize(cur_frame)

    stab_gpu = Stabilizer(gpu=True, downsample_ratio=1.0)
    stab_gpu.set_ref_frame(ref_frame)
    stab_gpu.stabilize(cur_frame)

    assert stab_cpu.cur_trans_matrix is not None
    assert stab_gpu.cur_trans_matrix is not None

    cpu_inliers = stab_cpu.get_cur_inliers_count()
    gpu_inliers = stab_gpu.get_cur_inliers_count()
    assert cpu_inliers is not None and gpu_inliers is not None
    assert gpu_inliers > 0
    assert gpu_inliers >= cpu_inliers * 0.2


@pytest.mark.parametrize('method', ['set_ref_frame', 'stabilize'])
def test_none_frame_raises_value_error(images, method):
    """A library call must raise, not exit the caller's process."""
    stab = Stabilizer()
    stab.set_ref_frame(images[1])
    with pytest.raises(ValueError, match='frame is None'):
        getattr(stab, method)(None)


@pytest.mark.parametrize('call', ['stabilize', 'create_binary_mask', 'warp_frame'])
def test_use_before_reference_raises_runtime_error(images, call):
    stab = Stabilizer(mask_use=False)
    args = {
        'stabilize': (images[0],),
        'create_binary_mask': (np.array([[10, 10, 5, 5]]), 'xywh'),
        'warp_frame': (images[0],),
    }[call]
    with pytest.raises(RuntimeError, match='Reference frame is not set'):
        getattr(stab, call)(*args)


@pytest.mark.parametrize(
    'boxes, box_format',
    [
        (np.array([[10, 10, 5, 5]]), 'not-a-format'),
        (np.array([[10, 10, 5, 5]]), 'circle'),
        (np.zeros((2, 3, 4)), 'polygon'),
        (np.array([[10, 10, 20, 20]]), 'polygon'),
        ([np.zeros((3, 3))], 'polygon'),
        ([np.zeros((2, 2))], 'polygon'),
    ],
)
def test_malformed_boxes_raise_value_error(images, boxes, box_format):
    stab = Stabilizer()
    stab.set_ref_frame(images[1])
    with pytest.raises(ValueError):
        stab.create_binary_mask(boxes, box_format)


def _match_pairs(stab, frames):
    cur_frame, ref_frame = frames
    stab.set_ref_frame(ref_frame)
    stab.stabilize(cur_frame)
    query, train = (
        (stab.cur_desc, stab.ref_desc) if stab.match_query_frame == 'current' else (stab.ref_desc, stab.cur_desc)
    )
    return {(m.queryIdx, m.trainIdx) for m in stab.get_matches(query, train)}, query, train


def test_invalid_match_bidirectional():
    with pytest.raises(ValueError, match='match_bidirectional'):
        Stabilizer(match_bidirectional='yes')


@pytest.mark.parametrize('detector_name, matcher_name', [('orb', 'bf'), ('sift', 'bf'), ('sift', 'flann')])
@pytest.mark.parametrize('match_query_frame', ['reference', 'current'])
def test_bidirectional_matches_are_mutual_one_way_matches(images, detector_name, matcher_name, match_query_frame):
    """
    Every two-way match is a one-way match that the reverse direction also keeps.

    ORB with FLANN is left out: its LSH index draws from OpenCV's global RNG, so two calls on the
    same descriptors need not return the same matches.
    """
    kw = dict(detector_name=detector_name, matcher_name=matcher_name, match_query_frame=match_query_frame)
    one_way, _, _ = _match_pairs(Stabilizer(**kw), images)
    stab = Stabilizer(match_bidirectional=True, **kw)
    two_way, query, train = _match_pairs(stab, images)
    reverse = {(m.trainIdx, m.queryIdx) for m in stab._match_one_way(train, query)}

    assert two_way
    assert two_way <= one_way
    assert two_way <= reverse
    assert two_way == one_way & reverse


@pytest.mark.parametrize('filter_type', ['none', 'distance'])
def test_bidirectional_is_a_no_op_for_cross_checked_bf(images, filter_type):
    """The CPU brute-force matcher already cross-checks unless the ratio test is used."""
    cur_frame, ref_frame = images
    matrices = []
    for bidirectional in (False, True):
        stab = Stabilizer(filter_type=filter_type, match_bidirectional=bidirectional)
        stab.set_ref_frame(ref_frame)
        stab.stabilize(cur_frame)
        matrices.append(stab.get_cur_trans_matrix())
    np.testing.assert_array_equal(*matrices)


def test_bidirectional_default_is_off_and_bit_identical(images):
    cur_frame, ref_frame = images
    matrices = []
    for kw in ({}, {'match_bidirectional': False}):
        stab = Stabilizer(downsample_ratio=1.0, **kw)
        stab.set_ref_frame(ref_frame)
        stab.stabilize(cur_frame)
        matrices.append(stab.get_cur_trans_matrix())
    assert Stabilizer().match_bidirectional is False
    np.testing.assert_array_equal(*matrices)
