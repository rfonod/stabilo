# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""
stabilo.py - Reference frame video stabilization with optional user-provided exclusion masks

This module provides the Stabilizer class for video or track stabilization using feature matching
and transformation estimation. It leverages OpenCV for the classical algorithms and kornia for the
optional learning-based ones.

The class supports various feature detectors, matchers, filtering methods, and transformation types.
Fine-tuning these parameters allows customization for specific video stabilization needs.

The parameters for the feature detectors, matchers, filtering methods, and transformations can be
fine-tuned to suit specific requirements, see https://github.com/rfonod/stabilo-optimize.

Key Features:
  - Video or bounding box (tracks) stabilization with respect to a reference frame.
  - Fine-tunable parameters for feature detectors, matchers, filtering methods, and transformations.
  - Classical feature detectors (ORB, SIFT, RootSIFT, BRISK, KAZE, AKAZE) and learning-based ones
    (XFeat, DISK, DeDoDe, KeyNet, LoFTR), paired with classical (BF, FLANN) or learned (LightGlue)
    matchers. All configurable options live in stabilo/cfg/default.yaml.
  - Projective or affine transformations for frame stabilization.
  - RANSAC-based algorithms for robust transformation matrix estimation.
  - CLAHE and pre-processing options for contrast enhancement.
  - Visualization and debugging features for keypoints, descriptors, and masks.
  - Optional CUDA GPU acceleration (gpu=True) for feature detection, matching, and frame warping,
    when built against a CUDA-enabled OpenCV. RANSAC-based transformation estimation has no OpenCV
    CUDA equivalent and always runs on CPU. See docs/cuda.md for building such an OpenCV.
  - A separate 'device' option (auto, cpu, cuda, mps) selects the torch device for the
    learning-based detectors and matchers only; it is unrelated to the 'gpu' option above.
  - An optional 'logger' keyword routes all messages to a caller-supplied logging.Logger.

Caveats:
  - Except for KeyNet, the learning-based detectors and LoFTR are upright models: matching degrades
    sharply once the current frame is rotated more than roughly 30 degrees from the reference frame.
    Use a classical detector or KeyNet for footage with large in-plane rotation.
  - The learning-based detectors are memory hungry at high resolution. Reduce downsample_ratio for
    large inputs; LoFTR in particular scales quadratically with the pixel count.
  - ransac_epipolar_threshold does not transfer across values of downsample_ratio. Keypoints are
    rescaled to full resolution before estimation, so the threshold is a full-resolution distance
    by default, while the localization error it separates arises in the processed image and is
    magnified by 1 / downsample_ratio. Re-tune the threshold when the ratio changes, or set
    ransac_threshold_space='processed' to express it in processed-image pixels instead.

Usage:
1. Create an instance of the 'Stabilizer' class with desired parameter configurations.
2. Set a reference frame using the 'set_ref_frame' method.
3. Stabilize any preceding or subsequent frames using the 'stabilize' method.
4. Access stabilized frames, bounding boxes, and transformation matrices using specific methods.
"""

import math
import os
from pathlib import Path
from typing import Union

import cv2
import numpy as np

from .utils import clip_polygon, four2xywh, is_box_rotated, load_config, setup_logger, timer, xywh2four, xywha2four
from .version_check import check_for_updates_once

# Configure logging
logger = setup_logger(__name__)

# Define the root directory
ROOT = Path(__file__).resolve().parents[0]

# Read the default parameters from a configuration file
cfg = load_config(ROOT / "cfg" / "default.yaml", logger)

# Profiling flag; set STABILO_PROFILE=1 to print per-call execution times
PROFILING = bool(int(os.environ.get("STABILO_PROFILE", "0")))


class _StrongestKeypoints:
    """
    Threshold-based OpenCV detector (BRISK, KAZE, AKAZE) capped to the n keypoints with the strongest
    response, as ORB and SIFT cap theirs. The threshold sets which responses count as keypoints, the
    cap how many are kept, so the cap holds at any image size.
    """

    def __init__(self, detector, n: int):
        self.detector = detector
        self.n = n

    def detectAndCompute(self, image: np.ndarray, mask: np.ndarray = None) -> tuple:
        kpts, desc = self.detector.detectAndCompute(image, mask)
        if len(kpts) > self.n:
            response = np.fromiter((kpt.response for kpt in kpts), dtype=np.float64, count=len(kpts))
            keep = np.sort(np.argsort(-response, kind='stable')[: self.n])
            kpts, desc = tuple(kpts[i] for i in keep), desc[keep]
        return kpts, desc


class Stabilizer:
    """
    Stabilize video frames, or the bounding boxes of objects in them, against a reference frame.

    Features are detected in the reference frame once and in every current frame, matched, and
    passed to a robust RANSAC-family estimator. The resulting matrix maps the current frame onto the
    reference frame; use it to warp the frame, to transform its boxes, or read it directly.
    """

    VALID_DETECTORS = ['orb', 'sift', 'rsift', 'brisk', 'kaze', 'akaze', 'xfeat', 'disk', 'dedode', 'keynet', 'loftr']
    VALID_GPU_DETECTORS = {'orb'}
    DL_DETECTORS = {'xfeat', 'disk', 'dedode', 'keynet', 'loftr'}
    SPARSE_DL_DETECTORS = {'xfeat', 'disk', 'dedode', 'keynet'}
    VALID_MATCHERS = ['bf', 'flann', 'lightglue']
    VALID_DEVICES = ['auto', 'cpu', 'cuda', 'mps']
    LIGHTGLUE_FEATURE_NAMES = {'disk': 'disk', 'dedode': 'dedodeg', 'keynet': 'keynet_affnet_hardnet'}
    DL_PIXEL_BUDGETS = {'xfeat': 2_000_000, 'disk': 500_000, 'dedode': 500_000, 'keynet': 500_000, 'loftr': 300_000}
    VALID_FILTER_TYPES = ['none', 'ratio', 'distance']
    VALID_TRANSFORMATION_TYPES = ['projective', 'affine']
    VALID_MATCH_QUERY_FRAMES = ['reference', 'current']
    VALID_RANSAC_THRESHOLD_SPACES = ['full', 'processed']
    VALID_RANSAC_METHODS_DICT = {
        'cv2.LMEDS': cv2.LMEDS,  # 4
        'cv2.RANSAC': cv2.RANSAC,  # 8
        'cv2.RHO': cv2.RHO,  # 16
        'cv2.USAC_DEFAULT': cv2.USAC_DEFAULT,  # 32
        'cv2.USAC_PARALLEL': cv2.USAC_PARALLEL,  # 33
        'cv2.USAC_FAST': cv2.USAC_FAST,  # 35
        'cv2.USAC_ACCURATE': cv2.USAC_ACCURATE,  # 36
        'cv2.USAC_PROSAC': cv2.USAC_PROSAC,  # 37
        'cv2.USAC_MAGSAC': cv2.USAC_MAGSAC,  # 38
    }
    RANSAC_METHOD_NAMES = {
        cv2.LMEDS: 'LMEDS',
        cv2.RANSAC: 'RANSAC',
        cv2.RHO: 'RHO',
        cv2.USAC_DEFAULT: 'USAC-Default (LO-RANSAC)',
        cv2.USAC_PARALLEL: 'USAC-Parallel (LO-RANSAC)',
        cv2.USAC_FAST: 'USAC-Fast (LO-RANSAC)',
        cv2.USAC_ACCURATE: 'USAC-Accurate (GC-RANSAC)',
        cv2.USAC_PROSAC: 'PROSAC',
        cv2.USAC_MAGSAC: 'MAGSAC++',
    }
    VALID_AFFINE_RANSAC_METHODS = {cv2.LMEDS, cv2.RANSAC}
    MASK_COORD_LIMIT = 2**30

    @classmethod
    def configurable_keys(cls) -> frozenset:
        """
        Every key that can be passed to Stabilizer(...) or set in a configuration file.

        These are exactly the keys of cfg/default.yaml, which is the single source of truth for
        the options. `logger` is not among them: it is a constructor-only argument, popped
        before the configuration is loaded. Exposed so a caller that forwards a user's
        configuration can filter or check it against stabilo rather than keeping its own copy
        of the list, which drifts as soon as stabilo gains an option.
        """
        return frozenset(cfg)

    @classmethod
    def describe_ransac_methods(cls, methods=None) -> list:
        """
        Render RANSAC methods as 'code (Name)' strings, sorted by code.
        """
        methods = cls.RANSAC_METHOD_NAMES if methods is None else methods
        return [f"{method} ({cls.RANSAC_METHOD_NAMES[method]})" for method in sorted(methods)]

    def __init__(self, **kwargs):
        """
        Create a stabilizer and build its detector, matcher, and estimator.

        Every option is a keyword argument that defaults to its value in cfg/default.yaml, and
        `Stabilizer.configurable_keys()` lists them. A keyword that is not one of them is ignored with
        a warning naming the nearest valid key. Learned models download their weights on first use.

        Keyword Args:
            detector_name (str): Feature detector: 'orb', 'sift', 'rsift' (RootSIFT), 'brisk', 'kaze',
                'akaze', or a learned one, 'xfeat', 'disk', 'dedode', 'keynet', 'loftr'.
            max_features (int): Keypoints kept in the current frame, the strongest by response.
            ref_multiplier (float): The reference frame keeps ref_multiplier x max_features keypoints.
            matcher_name (str): Descriptor matcher: 'bf', 'flann', or 'lightglue' (with 'disk',
                'dedode', or 'keynet' only). 'loftr' matches the image pair itself, so it ignores
                'bf' and 'flann' and rejects 'lightglue'.
            filter_type (str): Match filter: 'none', 'ratio' (Lowe's ratio test), or 'distance'.
            filter_ratio (float): Lowe's ratio for 'ratio', or the distance-threshold ratio for
                'distance'.
            match_query_frame (str): Whose descriptors are the knnMatch query, 'reference' or 'current'.
            match_bidirectional (bool): Also match in the opposite direction and keep only the matches
                that survive the filter both ways. Ignored by 'lightglue' and 'loftr'.
            transformation_type (str): 'projective' (3x3 homography) or 'affine' (2x3, partial affine).
            ransac_method (int): OpenCV robust-estimation flag, a value of VALID_RANSAC_METHODS_DICT
                (default 38, MAGSAC++). 'affine' supports only 4 (LMEDS) and 8 (RANSAC).
            ransac_epipolar_threshold (float): Reprojection-error threshold, in the pixels named by
                ransac_threshold_space.
            ransac_threshold_space (str): 'full' to measure the threshold in full-resolution pixels,
                or 'processed' to measure it in pixels of the downsampled image, which keeps it fixed
                relative to keypoint localization noise as downsample_ratio changes.
            ransac_max_iter (int): Maximum RANSAC iterations.
            ransac_confidence (float): Required RANSAC confidence level.
            mask_use (bool): Exclude the boxes passed to set_ref_frame() and stabilize() from
                feature detection. When False the boxes are discarded.
            mask_margin_ratio (float): Fraction by which each excluded region is grown.
            clahe (bool): Apply CLAHE contrast enhancement before detection.
            downsample_ratio (float): Detect on a frame resized by this factor; keypoints are scaled
                back to full resolution. Use 1.0 for coordinate-exact work.
            gpu (bool): OpenCV CUDA acceleration of detection, matching, and warping. Needs a
                CUDA-enabled OpenCV and a detector in VALID_GPU_DETECTORS.
            gpu_device_id (int): CUDA device index used when gpu is True.
            device (str): Torch device for the learned detectors and matchers: 'auto' (cuda, then
                mps, then cpu), 'cpu', 'cuda', or 'mps'. Independent of gpu.
            sift_enable_precise_upscale (bool): SIFT and RootSIFT precise sub-pixel upscaling at
                octave -1.
            rsift_eps (float): Epsilon added to the L1 norm in RootSIFT descriptor normalization.
            brisk_threshold (int): BRISK AGAST detection threshold.
            kaze_threshold (float): KAZE detector response threshold.
            akaze_threshold (float): AKAZE detector response threshold.
            loftr_weights (str): LoFTR pretrained weights, 'outdoor' or 'indoor'.
            loftr_confidence (float): Minimum LoFTR correspondence confidence to keep.
            disk_weights (str): DISK pretrained weights, 'depth' or 'epipolar'.
            dedode_detector_weights (str): DeDoDe detector weights.
            dedode_descriptor_weights (str): DeDoDe descriptor weights.
            viz (bool): Retain keypoints, masks, and inliers for visualization.
            benchmark (bool): Fall back to the identity matrix instead of the last known one when
                estimation fails, and skip the resolution warning and the update check.
            min_good_match_count_warning (int): Warn when fewer good matches than this are found.
            min_inliers_match_count_warning (int): Warn when fewer inliers than this are found.
            logger (logging.Logger): Logger that receives every message, instead of stabilo's own.
                It is not a configuration key.

        Raises:
            ValueError: If an option is out of range, or options are incompatible (for example
                gpu=True with a learned detector, or 'affine' with an unsupported ransac_method).
        """
        self.logger = kwargs.pop('logger', None) or logger
        self._load_configuration(kwargs)
        self._validate_arguments()
        self._torch_device = None
        if self.detector_name in self.DL_DETECTORS or self.matcher_name == 'lightglue':
            from . import dl  # noqa: PLC0415

            self._torch_device = dl.resolve_device(self.device)
        if self.gpu:
            cv2.cuda.setDevice(self.gpu_device_id)
        self._initialize_variables()
        self._create_feature_detectors()
        self._create_matcher()
        self._create_transformer()
        self._create_helpers()
        if self.gpu:
            self._create_gpu_buffers()
        if not self.benchmark:
            check_for_updates_once(self.logger)

    def _load_configuration(self, kwargs):
        """
        Load configuration parameters, using defaults if not provided.

        Only the keys of cfg/default.yaml are honoured, so a keyword argument that is not one of
        them has no effect and a misspelled parameter runs with the default. Unknown keys are
        warned about, with the nearest valid name, rather than raising: callers that forward a
        user's configuration block verbatim may carry keys stabilo does not know, and an
        exception here would turn a typo in a downstream config into a crash inside this
        constructor. A caller that wants strictness can check `Stabilizer.configurable_keys()`
        before constructing.
        """
        for key, value in cfg.items():
            setattr(self, key, kwargs.get(key, value))

        unknown = [key for key in kwargs if key not in cfg]
        if unknown:
            import difflib  # noqa: PLC0415 - only needed on the error path

            described = []
            for key in sorted(unknown):
                close = difflib.get_close_matches(key, cfg, n=1, cutoff=0.7)
                described.append(f"'{key}'" + (f" (did you mean '{close[0]}'?)" if close else ''))
            self.logger.warning(
                f"Ignoring {len(described)} unknown Stabilizer argument(s): {', '.join(described)}. "
                "Only the keys of stabilo/cfg/default.yaml are configurable; the defaults are used "
                "for anything else. Run 'stabilo config show' to list them."
            )

    def _initialize_variables(self):
        """
        Initialize internal variables for the Stabilizer.
        """
        self.ref_frame, self.cur_frame = None, None
        self.ref_frame_gray, self.cur_frame_gray = None, None
        self.ref_boxes, self.cur_boxes = None, None
        self.ref_mask, self.cur_mask = None, None
        self.ref_kpts, self.cur_kpts = None, None
        self.ref_desc, self.cur_desc = None, None
        self.ref_desc_gpu = None
        self.ref_pts, self.cur_pts = None, None
        self.cur_trans_matrix, self.trans_matrix_last_known = None, None
        self.cur_inliers, self.cur_inliers_count = None, None
        self._cur_matches = None
        self.h, self.w = None, None
        self.identity_matrix = None
        self.gpu_stream = None
        self._gpu_frame_buf, self._gpu_mask_buf = None, None
        self._gpu_cur_desc_buf, self._gpu_warp_buf = None, None
        self._loftr = None
        self._loftr_ref_tensor, self._loftr_cur_tensor = None, None
        self._loftr_ref_mask_ds, self._loftr_cur_mask_ds = None, None

    def _create_feature_detectors(self):
        """
        Create feature detectors and descriptor extractors based on the provided configurations.
        """
        self.detector_cur, self.detector_ref = self._create_detector(self.detector_name)
        self.norm_type = self._get_norm_type()

    def _create_detector(self, detector_name: str):
        """
        Create a feature detector based on the provided detector name.
        """
        if detector_name == "orb":
            return self._create_orb_detectors()
        elif detector_name in ["sift", "rsift"]:
            return self._create_sift_detectors()
        elif detector_name == "brisk":
            return self._create_brisk_detectors()
        elif detector_name == "kaze":
            return self._create_kaze_detectors()
        elif detector_name == "akaze":
            return self._create_akaze_detectors()
        elif detector_name in self.SPARSE_DL_DETECTORS:
            from . import dl  # noqa: PLC0415

            return dl.create_dl_detectors(self)
        elif detector_name == "loftr":
            from . import dl  # noqa: PLC0415

            self._loftr = dl.create_loftr(self)
            return None, None

    def _create_orb_detectors(self):
        """
        Create ORB detectors and descriptor extractors.
        """
        return (
            cv2.cuda.ORB_create(self.max_features) if self.gpu else cv2.ORB_create(self.max_features),
            cv2.cuda.ORB_create(round(self.ref_multiplier * self.max_features))
            if self.gpu
            else cv2.ORB_create(round(self.ref_multiplier * self.max_features)),
        )

    def _create_sift_detectors(self):
        """
        Create SIFT detectors and descriptor extractors.
        """
        return (
            cv2.cuda.SIFT_create(self.max_features)
            if self.gpu
            else cv2.SIFT_create(self.max_features, enable_precise_upscale=self.sift_enable_precise_upscale),
            cv2.cuda.SIFT_create(round(self.ref_multiplier * self.max_features))
            if self.gpu
            else cv2.SIFT_create(
                round(self.ref_multiplier * self.max_features),
                enable_precise_upscale=self.sift_enable_precise_upscale,
            ),
        )

    def _create_brisk_detectors(self):
        """
        Create BRISK detectors and descriptor extractors.
        """
        return self._strongest_pair(lambda: cv2.BRISK_create(thresh=round(self.brisk_threshold)))

    def _create_kaze_detectors(self):
        """
        Create KAZE detectors and descriptor extractors.
        """
        return self._strongest_pair(lambda: cv2.KAZE_create(threshold=self.kaze_threshold))

    def _create_akaze_detectors(self):
        """
        Create AKAZE detectors and descriptor extractors.
        """
        return self._strongest_pair(lambda: cv2.AKAZE_create(threshold=self.akaze_threshold))

    def _strongest_pair(self, create):
        """
        Wrap a threshold-based detector so that the current and reference frames keep at most
        max_features and ref_multiplier x max_features keypoints, the strongest by response.
        """
        return (
            _StrongestKeypoints(create(), self.max_features),
            _StrongestKeypoints(create(), round(self.ref_multiplier * self.max_features)),
        )

    def _get_norm_type(self):
        """
        Get the norm type based on the detector name.
        """
        if self.detector_name in ["orb", "brisk", "akaze"]:
            return cv2.NORM_HAMMING  # N.B.: if ORB is using WTA_K == 3 or 4, cv.NORM_HAMMING2 should be used
        elif self.detector_name in ["sift", "rsift", "kaze"]:
            return cv2.NORM_L2
        elif self.detector_name in self.SPARSE_DL_DETECTORS:
            return cv2.NORM_L2
        elif self.detector_name == "loftr":
            return None

    def _create_matcher(self):
        """
        Create the feature matcher based on the provided configurations.
        """
        if self.detector_name == "loftr":
            self.matcher = None
            if not self.benchmark:
                self.logger.info("LoFTR is detector-free; matcher and filter settings are ignored.")
            return
        if self.matcher_name == "bf":
            self.matcher = self._create_brute_force_matcher()
        elif self.matcher_name == "flann":
            self.matcher = self._create_flann_matcher()
        elif self.matcher_name == "lightglue":
            from . import dl  # noqa: PLC0415

            self.matcher = dl.create_lightglue_matcher(self)

    def _create_brute_force_matcher(self):
        """
        Create a brute-force matcher.
        """
        if self.gpu:
            if self.filter_type != 'ratio':
                self.logger.warning(
                    f"GPU brute-force matcher does not support crossCheck; matches will not be "
                    f"mutually verified as they would be on CPU with filter_type='{self.filter_type}'."
                )
            return cv2.cuda.DescriptorMatcher_createBFMatcher(self.norm_type)
        return cv2.BFMatcher(self.norm_type, crossCheck=(True, False)[self.filter_type == 'ratio'])

    def _create_flann_matcher(self):
        """
        Create a FLANN-based matcher.
        """
        if self.norm_type in [cv2.NORM_HAMMING, cv2.NORM_HAMMING2]:
            index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
        elif self.norm_type == cv2.NORM_L2:
            index_params = dict(algorithm=0, trees=5)
        search_params = dict(checks=100)
        return (
            cv2.cuda.DescriptorMatcher_createFlannBasedMatcher(index_params, search_params)
            if self.gpu
            else cv2.FlannBasedMatcher(index_params, search_params)
        )

    def _create_transformer(self):
        """
        Create the transformation matrix estimator and frame warper based on the provided configurations.
        """
        if self.transformation_type == 'projective':
            self.transformer = cv2.findHomography
            self.warper = cv2.cuda.warpPerspective if self.gpu else cv2.warpPerspective
            self.identity_matrix = np.eye(3)
        elif self.transformation_type == 'affine':
            self.transformer = cv2.estimateAffinePartial2D
            self.warper = cv2.cuda.warpAffine if self.gpu else cv2.warpAffine
            self.identity_matrix = np.eye(2, 3)

    def _create_helpers(self):
        """
        Create helper objects for grayscale conversion, CLAHE, and resizing.
        """
        self.grayscale_converter = cv2.cuda.cvtColor if self.gpu else cv2.cvtColor
        self.claher = (
            cv2.cuda.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
            if self.gpu
            else cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
        )
        self.resizer = cv2.cuda.resize if self.gpu else cv2.resize

    def _create_gpu_buffers(self):
        """
        Create a persistent CUDA stream and reusable GpuMat buffers to avoid per-call allocation.
        """
        self.gpu_stream = cv2.cuda_Stream()
        self._gpu_frame_buf = cv2.cuda_GpuMat()
        self._gpu_mask_buf = cv2.cuda_GpuMat()
        self._gpu_cur_desc_buf = cv2.cuda_GpuMat()
        self._gpu_warp_buf = cv2.cuda_GpuMat()

    @timer(PROFILING)
    def set_ref_frame(self, frame: np.ndarray, boxes: np.ndarray = None, box_format: str = 'xywh') -> None:
        """
        Set the frame that every later frame is aligned to, and detect its features.

        Call it again to change the reference.

        Args:
            frame: BGR image.
            boxes: Regions to exclude from feature detection, typically moving objects, one per row
                in box_format. Ignored when mask_use is False.
            box_format: 'xywh', 'xywha', 'four', 'polygon', or 'circle'; see create_binary_mask().

        Raises:
            ValueError: If frame is None, or boxes do not fit box_format.
        """
        self.process_frame(frame, boxes, box_format, is_reference=True)

    @timer(PROFILING)
    def stabilize(self, frame: np.ndarray, boxes: np.ndarray = None, box_format: str = 'xywh') -> None:
        """
        Estimate the transformation that maps a frame onto the reference frame.

        Read the result with warp_cur_frame(), transform_cur_boxes(), or get_cur_trans_matrix().
        When estimation fails, the last successful matrix is kept (the identity when benchmark is
        True).

        Args:
            frame: BGR image to stabilize.
            boxes: Regions to exclude from feature detection, one per row in box_format; these are
                also the boxes that transform_cur_boxes() maps. Ignored when mask_use is False, in
                which case transform_cur_boxes() returns None.
            box_format: 'xywh', 'xywha', 'four', 'polygon', or 'circle'; see create_binary_mask().

        Raises:
            ValueError: If frame is None, or boxes do not fit box_format.
            RuntimeError: If no reference frame has been set.
        """
        success = self.process_frame(frame, boxes, box_format, is_reference=False)
        if success:
            if self.detector_name == 'loftr':
                self.ref_pts, self.cur_pts = self._match_loftr()
                self.calculate_transformation_matrix()
                return
            if self.match_query_frame == 'current':
                matches = self.get_matches(self.cur_desc, self.ref_desc)  # query = current frame
                if matches and self.ref_kpts is not None and self.cur_kpts is not None:
                    self.cur_pts = np.float32([self.cur_kpts[m.queryIdx].pt for m in matches]).reshape(-1, 2)
                    self.ref_pts = np.float32([self.ref_kpts[m.trainIdx].pt for m in matches]).reshape(-1, 2)
                else:
                    self.ref_pts = []
                    self.cur_pts = []
            else:
                matches = self.get_matches(self.ref_desc, self.cur_desc)  # query = reference frame
                if matches and self.ref_kpts is not None and self.cur_kpts is not None:
                    self.ref_pts = np.float32([self.ref_kpts[m.queryIdx].pt for m in matches]).reshape(-1, 2)
                    self.cur_pts = np.float32([self.cur_kpts[m.trainIdx].pt for m in matches]).reshape(-1, 2)
                else:
                    self.ref_pts = []
                    self.cur_pts = []
            self.calculate_transformation_matrix()

    def process_frame(
        self, frame: np.ndarray, boxes: np.ndarray = None, box_format: str = 'xywh', is_reference: bool = False
    ) -> bool:
        """
        Store a frame and its boxes, build its exclusion mask, and detect its features.

        Called by set_ref_frame() and stabilize(). Returns True.

        Raises:
            ValueError: If frame is None, or boxes do not fit box_format.
            RuntimeError: If is_reference is False and no reference frame has been set.
        """
        if frame is None:
            raise ValueError(f'{"Reference" if is_reference else "Current"} frame is None.')
        if not is_reference and self.h is None:
            raise RuntimeError("Reference frame is not set; call set_ref_frame() before stabilize().")

        if self.mask_use:
            if boxes is None:
                self.logger.warning(
                    f'Mask is set to be used, but no bounding boxes were provided for the '
                    f'{"reference" if is_reference else "current"} frame.'
                )
        else:
            boxes = None  # if mask is not to be used, ignore the bounding boxes even if provided

        if is_reference:
            self.h, self.w = frame.shape[:2]
            self._warn_dl_resolution()
            self.ref_frame, self.ref_boxes, self.ref_box_format = frame, boxes, box_format
        else:
            self.cur_frame, self.cur_boxes, self.cur_box_format = frame, boxes, box_format

        mask = None if boxes is None else self.create_binary_mask(boxes, box_format)
        kpts, desc, frame_gray = self.get_features_and_descriptors(frame, mask, is_reference)

        if is_reference:
            self.ref_kpts, self.ref_desc, self.ref_frame_gray = kpts, desc, frame_gray
            if self.gpu and desc is not None:
                self.ref_desc_gpu = cv2.cuda_GpuMat()
                self.ref_desc_gpu.upload(desc, self.gpu_stream)
                self.gpu_stream.waitForCompletion()
            else:
                self.ref_desc_gpu = None
        else:
            self.cur_kpts, self.cur_desc, self.cur_frame_gray = kpts, desc, frame_gray

        if self.viz:
            if is_reference:
                self.ref_mask = mask
                self.ref_pts = (
                    np.array([ref_kpt.pt for ref_kpt in self.ref_kpts], dtype=np.float32).reshape(-1, 2)
                    if self.ref_kpts is not None
                    else []
                )
            else:
                self.cur_mask = mask

        return True

    def _warn_dl_resolution(self) -> None:
        """
        Warn when a deep-learning detector will run on frames large enough to strain system memory.
        """
        budget = self.DL_PIXEL_BUDGETS.get(self.detector_name)
        if budget is None or self.benchmark:
            return
        width, height = round(self.w * self.downsample_ratio), round(self.h * self.downsample_ratio)
        pixels = width * height
        if pixels <= budget:
            return
        suggested = min(1.0, math.floor(100 * (budget / (self.w * self.h)) ** 0.5) / 100)
        scaling = " and scales quadratically with the pixel count" if self.detector_name == 'loftr' else ""
        self.logger.warning(
            f"'{self.detector_name}' will process {width}x{height} ({pixels / 1e6:.2f} MP) frames at "
            f"downsample_ratio={self.downsample_ratio}, above the {budget / 1e6:.2f} MP guideline for this "
            f"detector. It can exhaust system memory at this size{scaling}. "
            f"Consider downsample_ratio <= {suggested:.2f}."
        )

    @timer(PROFILING)
    def get_features_and_descriptors(
        self, frame: np.ndarray, mask: np.ndarray = None, ref_frame: bool = False
    ) -> tuple:
        """
        Detect keypoints in a frame and describe them, honouring the mask and downsample_ratio.

        Returns:
            A (keypoints, descriptors, gray_frame) tuple. Keypoints are in full-resolution
                coordinates and gray_frame is None unless viz is True. All three are None for a
                None frame or a failed detection, and descriptors is None when no keypoints are
                found. 'loftr' detects nothing here: it only caches the frame for matching.
        """
        if frame is None:
            return None, None, None

        if self.detector_name in self.DL_DETECTORS:
            return self._get_features_and_descriptors_dl(frame, mask, ref_frame)

        if self.gpu:
            self._gpu_frame_buf.upload(frame, self.gpu_stream)
            frame = self._gpu_frame_buf
            if mask is not None:
                self._gpu_mask_buf.upload(mask, self.gpu_stream)
                mask = self._gpu_mask_buf
            frame = self.grayscale_converter(frame, cv2.COLOR_BGR2GRAY, stream=self.gpu_stream)
        else:
            frame = self.grayscale_converter(frame, cv2.COLOR_BGR2GRAY)

        if self.clahe:
            frame = self.claher.apply(frame, stream=self.gpu_stream) if self.gpu else self.claher.apply(frame)

        frame_gray = frame if self.viz else None

        if self.downsample_ratio != 1.0:
            if self.gpu:
                frame = self.resizer(
                    frame, (0, 0), fx=self.downsample_ratio, fy=self.downsample_ratio, stream=self.gpu_stream
                )
                mask = (
                    self.resizer(
                        mask, (0, 0), fx=self.downsample_ratio, fy=self.downsample_ratio, stream=self.gpu_stream
                    )
                    if mask is not None
                    else None
                )
            else:
                frame = self.resizer(frame, (0, 0), fx=self.downsample_ratio, fy=self.downsample_ratio)
                mask = (
                    self.resizer(mask, (0, 0), fx=self.downsample_ratio, fy=self.downsample_ratio)
                    if mask is not None
                    else None
                )

        detector = self.detector_ref if ref_frame else self.detector_cur
        try:
            if self.gpu:
                kpts_gpu, desc_gpu = detector.detectAndComputeAsync(frame, mask, stream=self.gpu_stream)
                kpts = detector.convert(kpts_gpu)
                desc = desc_gpu.download(stream=self.gpu_stream) if desc_gpu is not None else None
            else:
                kpts, desc = detector.detectAndCompute(frame, mask)
        except cv2.error as e:
            self.logger.warning(f"Features and descriptors couldn't be found. \n Error: {e}")
            return None, None, None
        finally:
            if self.gpu:
                self.gpu_stream.waitForCompletion()

        if self.detector_name == 'rsift' and desc is not None:
            desc /= desc.sum(axis=1, keepdims=True) + self.rsift_eps
            desc = np.sqrt(desc)

        if self.downsample_ratio != 1.0:
            for kpt in kpts:
                kpt.pt = (kpt.pt[0] / self.downsample_ratio, kpt.pt[1] / self.downsample_ratio)

        if self.gpu and frame_gray is not None:
            frame_gray = frame_gray.download()

        return kpts, desc, frame_gray

    def _get_features_and_descriptors_dl(self, frame: np.ndarray, mask: np.ndarray, ref_frame: bool) -> tuple:
        """
        Feature extraction path for the deep-learning (kornia) detectors.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.clahe:
            gray = self.claher.apply(gray)
        frame_gray = gray if self.viz else None
        ratio = self.downsample_ratio

        if self.detector_name == 'loftr':
            model_input, mask_ds = gray, mask
            if ratio != 1.0:
                model_input = cv2.resize(gray, (0, 0), fx=ratio, fy=ratio)
                mask_ds = cv2.resize(mask, (0, 0), fx=ratio, fy=ratio) if mask is not None else None
            from . import dl  # noqa: PLC0415

            tensor = dl.to_tensor_gray(model_input, self._torch_device)
            if ref_frame:
                self._loftr_ref_tensor, self._loftr_ref_mask_ds = tensor, mask_ds
            else:
                self._loftr_cur_tensor, self._loftr_cur_mask_ds = tensor, mask_ds
            return None, None, frame_gray

        detector = self.detector_ref if ref_frame else self.detector_cur
        if detector.wants == 'gray':
            model_input = gray
        elif self.clahe:
            model_input = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            model_input = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mask_ds = mask
        if ratio != 1.0:
            model_input = cv2.resize(model_input, (0, 0), fx=ratio, fy=ratio)
            mask_ds = cv2.resize(mask, (0, 0), fx=ratio, fy=ratio) if mask is not None else None

        try:
            kpts, desc = detector.detectAndCompute(model_input, mask_ds)
        except (RuntimeError, ValueError) as e:
            from . import dl  # noqa: PLC0415

            if dl.is_resource_error(e):
                raise
            self.logger.warning(f"Features and descriptors couldn't be found. \n Error: {e}")
            return None, None, None

        if ratio != 1.0:
            for kpt in kpts:
                kpt.pt = (kpt.pt[0] / ratio, kpt.pt[1] / ratio)

        return kpts, desc, frame_gray

    def _match_loftr(self) -> tuple:
        """
        Produce reference/current point correspondences using LoFTR.
        """
        if self._loftr_ref_tensor is None:
            raise RuntimeError("Reference frame is not set; call set_ref_frame() before stabilize().")

        from . import dl  # noqa: PLC0415

        ref_xy, cur_xy, conf = self._loftr.match(self._loftr_ref_tensor, self._loftr_cur_tensor)
        keep = conf >= self.loftr_confidence
        ref_xy, cur_xy = ref_xy[keep], cur_xy[keep]

        if self._loftr_ref_mask_ds is not None and len(ref_xy):
            keep = dl.filter_by_mask(ref_xy, self._loftr_ref_mask_ds)
            ref_xy, cur_xy = ref_xy[keep], cur_xy[keep]
        if self._loftr_cur_mask_ds is not None and len(cur_xy):
            keep = dl.filter_by_mask(cur_xy, self._loftr_cur_mask_ds)
            ref_xy, cur_xy = ref_xy[keep], cur_xy[keep]

        if self.downsample_ratio != 1.0:
            ref_xy = ref_xy / self.downsample_ratio
            cur_xy = cur_xy / self.downsample_ratio

        if len(ref_xy) <= self.min_good_match_count_warning:
            self.logger.warning(f'Only {len(ref_xy)} good matches were found.')

        return ref_xy.astype(np.float32).reshape(-1, 2), cur_xy.astype(np.float32).reshape(-1, 2)

    @timer(PROFILING)
    def get_matches(self, desc1: np.ndarray, desc2: np.ndarray) -> list:
        """
        Match two descriptor sets with the configured matcher and filter.

        With match_bidirectional, only the matches that also survive the filter with desc2 as the
        query are kept, in their desc1-query order.

        Returns:
            The surviving cv2.DMatch list, with desc1 as the query; empty if either set is None.
        """
        if desc1 is None or desc2 is None:
            self.logger.warning("One of the descriptors is invalid.")
            return []

        if self.matcher_name == 'lightglue':
            if desc1 is self.ref_desc:
                kpts1, kpts2 = self.ref_kpts, self.cur_kpts
            else:
                kpts1, kpts2 = self.cur_kpts, self.ref_kpts
            good_matches = self.matcher.match(desc1, desc2, kpts1, kpts2, (self.h, self.w))
            if len(good_matches) <= self.min_good_match_count_warning:
                self.logger.warning(f'Only {len(good_matches)} good matches were found.')
            return list(good_matches)

        good_matches = self._match_one_way(desc1, desc2)
        cross_checked = self.matcher_name == 'bf' and self.filter_type != 'ratio' and not self.gpu
        if self.match_bidirectional and good_matches and not cross_checked:
            reverse = {(m.trainIdx, m.queryIdx) for m in self._match_one_way(desc2, desc1)}
            good_matches = [m for m in good_matches if (m.queryIdx, m.trainIdx) in reverse]

        if len(good_matches) <= self.min_good_match_count_warning:
            self.logger.warning(f'Only {len(good_matches)} good matches were found.')

        return good_matches

    def _match_one_way(self, desc1: np.ndarray, desc2: np.ndarray) -> list:
        """
        Match desc1 (the query) against desc2 and apply the configured filter.

        Returns:
            The surviving cv2.DMatch list; empty if OpenCV fails to match.
        """
        if self.gpu:
            if desc1 is self.ref_desc:
                desc1 = self.ref_desc_gpu
            else:
                self._gpu_cur_desc_buf.upload(desc1, self.gpu_stream)
                desc1 = self._gpu_cur_desc_buf
            if desc2 is self.ref_desc:
                desc2 = self.ref_desc_gpu
            else:
                self._gpu_cur_desc_buf.upload(desc2, self.gpu_stream)
                desc2 = self._gpu_cur_desc_buf

        try:
            if self.filter_type in ('none', 'distance'):
                if self.gpu:
                    gpu_matches = self.matcher.matchAsync(desc1, desc2, stream=self.gpu_stream)
                    self.gpu_stream.waitForCompletion()
                    matches = self.matcher.matchConvert(gpu_matches)
                else:
                    matches = self.matcher.match(desc1, desc2, None)
                if self.filter_type == 'none' or not matches:
                    good_matches = list(matches)
                else:
                    matches = sorted(matches, key=lambda x: x.distance)
                    min_dist, max_dist = matches[0].distance, matches[-1].distance
                    good_thresh = min_dist + (max_dist - min_dist) * self.filter_ratio
                    good_matches = [m for m in matches if m.distance <= good_thresh]
            elif self.filter_type == 'ratio':
                if self.gpu:
                    gpu_matches = self.matcher.knnMatchAsync(desc1, desc2, 2, stream=self.gpu_stream)
                    self.gpu_stream.waitForCompletion()
                    matches = self.matcher.knnMatchConvert(gpu_matches)
                else:
                    matches = self.matcher.knnMatch(desc1, desc2, k=2)
                good_matches = []
                for pair in matches:
                    if len(pair) == 2:
                        m, n = pair
                        if m.distance < self.filter_ratio * n.distance:
                            good_matches.append(m)
        except cv2.error as e:
            self.logger.error(f"Matches couldn't be found. \n Error: {e}")
            return []

        return list(good_matches)

    @timer(PROFILING)
    def calculate_transformation_matrix(self) -> None:
        """
        Estimate the current-to-reference matrix from the point correspondences found by stabilize().

        Needs at least four correspondences. On failure the matrix falls back to the last known one
        (the identity when benchmark is True) and the inlier count becomes None.
        """
        if self.ref_pts is not None and self.cur_pts is not None and len(self.ref_pts) >= 4 and len(self.cur_pts) >= 4:
            try:
                self.cur_trans_matrix, inliers = self.transformer(
                    self.cur_pts,
                    self.ref_pts,
                    maxIters=self.ransac_max_iter,
                    method=self.ransac_method,
                    confidence=self.ransac_confidence,
                    ransacReprojThreshold=self.get_ransac_reproj_threshold(),
                )
            except cv2.error as e:
                self.logger.exception(f"Transformation matrix couldn't be calculated.\n Error: {e}")
                self.cur_trans_matrix = self.identity_matrix.copy() if self.benchmark else self.trans_matrix_last_known
                inliers = np.full((len(self.cur_pts), 1), False, dtype=bool)
                inliers_count = None
                if not self.benchmark:
                    self.logger.warning("Re-using the last known transformation matrix.")
            else:
                if self.cur_trans_matrix is not None:
                    self.trans_matrix_last_known = self.cur_trans_matrix
                    inliers_count = sum(inliers.ravel().tolist())
                    if inliers_count <= self.min_inliers_match_count_warning:
                        self.logger.warning(
                            f'Only {inliers_count} inliers points were used to estimate the transformation matrix.'
                        )
                else:
                    self.logger.warning('Transformation matrix is None.')
                    self.cur_trans_matrix = (
                        self.identity_matrix.copy() if self.benchmark else self.trans_matrix_last_known
                    )
                    inliers = np.full((len(self.cur_pts), 1), False, dtype=bool)
                    inliers_count = None
                    if not self.benchmark:
                        self.logger.warning("Re-using the last known transformation matrix.")
        else:
            self.logger.warning('Not enough points to estimate the transformation matrix.')
            self.cur_trans_matrix = self.identity_matrix.copy() if self.benchmark else self.trans_matrix_last_known
            if not self.benchmark:
                self.logger.warning("Re-using the last known transformation matrix.")
            inliers = np.full((len(self.cur_pts), 1), False, dtype=bool)
            inliers_count = None

        self.cur_inliers = inliers
        self.cur_inliers_count = inliers_count
        self._cur_matches = (self.cur_pts, self.ref_pts, inliers) if inliers_count is not None else None

    @timer(PROFILING)
    def create_binary_mask(self, boxes: np.ndarray, box_format: str) -> np.ndarray:
        """
        Build a detection mask of the reference frame's size that excludes the given regions.

        Each region is grown by mask_margin_ratio, and regions with non-finite coordinates are
        skipped with a warning. The box formats, one region per row:

        - 'xywh': [x_center, y_center, width, height], axis-aligned
        - 'xywha': [x_center, y_center, width, height, angle_degrees], oriented
        - 'four': [x1, y1, x2, y2, x3, y3, x4, y4], four corners, oriented or axis-aligned
        - 'polygon': [x1, y1, ..., xN, yN] per row, or one (N, 2) array per polygon
        - 'circle': [x_center, y_center, radius]

        Args:
            boxes: Regions to exclude.
            box_format: One of the formats above.

        Returns:
            A uint8 mask, 255 where features may be detected and 0 in the excluded regions.

        Raises:
            ValueError: If box_format is not one of the formats above, or boxes do not fit it.
            RuntimeError: If no reference frame has been set, so the mask size is unknown.
        """
        if self.h is None or self.w is None:
            raise RuntimeError("Reference frame is not set; call set_ref_frame() first.")

        mask = np.full((self.h, self.w), 255, dtype=np.uint8)

        if box_format == 'xywha':
            # Oriented bounding boxes with explicit angle
            for box in self._drop_non_finite(boxes):
                xc, yc, wb, hb, angle = box
                # Apply margin
                wb_margin = wb * (1 + self.mask_margin_ratio)
                hb_margin = hb * (1 + self.mask_margin_ratio)
                # Convert to four-point format with margin
                box_with_margin = np.array([[xc, yc, wb_margin, hb_margin, angle]])
                four_points = xywha2four(box_with_margin)[0]
                self._exclude_polygon(mask, np.trunc(four_points.reshape(4, 2)))

        elif box_format == 'four':
            # Four-point format - check if boxes are rotated
            for box in self._drop_non_finite(boxes):
                if is_box_rotated(box):
                    # Oriented box - use polygon filling
                    # Apply margin by scaling around center
                    points = box.reshape(4, 2)
                    center = points.mean(axis=0)
                    # Scale points away from center to apply margin
                    scale_factor = 1 + self.mask_margin_ratio
                    self._exclude_polygon(mask, np.trunc(center + (points - center) * scale_factor))
                else:
                    # Axis-aligned box - use fast rectangular masking
                    self._exclude_rectangle(mask, *four2xywh(box.reshape(1, -1))[0])

        elif box_format == 'xywh':
            # Axis-aligned boxes
            for box in self._drop_non_finite(boxes):
                self._exclude_rectangle(mask, *box)

        elif box_format == 'polygon':
            # Polygon masks (arbitrary number of vertices)
            for points in self._drop_non_finite(self._normalize_polygon_masks(boxes)):
                center = points.mean(axis=0)
                self._exclude_polygon(mask, np.round(center + (points - center) * (1 + self.mask_margin_ratio)))

        elif box_format == 'circle':
            # Circle masks [xc, yc, radius]
            circles = np.asarray(boxes, dtype=np.float32)
            if circles.ndim == 1:
                circles = circles.reshape(1, -1)
            if circles.ndim != 2 or circles.shape[1] != 3:
                raise ValueError("Circle format requires shape (N, 3) with [x_center, y_center, radius].")
            for xc, yc, radius in self._drop_non_finite(circles):
                radius_margin = max(int(round(radius * (1 + self.mask_margin_ratio))), 1)
                center = int(round(xc)), int(round(yc))
                nearest = min(max(center[0], 0), self.w), min(max(center[1], 0), self.h)
                if np.hypot(center[0] - nearest[0], center[1] - nearest[1]) > radius_margin + 1:
                    continue
                cv2.circle(mask, center, radius_margin, 0, thickness=-1)

        else:
            raise ValueError(f"Unsupported box format: {box_format}")

        return mask

    def _drop_non_finite(self, boxes) -> list:
        """
        Return the boxes whose coordinates are all finite, warning about any that are not.
        """
        finite = [box for box in boxes if np.isfinite(box).all()]
        if len(finite) < len(boxes):
            self.logger.warning(f"Skipped {len(boxes) - len(finite)} exclusion region(s) with non-finite coordinates.")
        return finite

    def _exclude_rectangle(self, mask: np.ndarray, xc: float, yc: float, wb: float, hb: float) -> None:
        """
        Zero the part of an axis-aligned box, grown by the mask margin, that lies inside the mask.

        Both ends are clipped to the frame: a negative end index would count from the far edge, so
        a box wholly left of or above the frame would otherwise exclude nearly the whole frame.
        """
        wb += wb * self.mask_margin_ratio
        hb += hb * self.mask_margin_ratio
        h, w = mask.shape[:2]
        x1, x2 = (min(max(int(x), 0), w) for x in (xc - wb / 2, xc + wb / 2))
        y1, y2 = (min(max(int(y), 0), h) for y in (yc - hb / 2, yc + hb / 2))
        mask[y1:y2, x1:x2] = 0

    def _exclude_polygon(self, mask: np.ndarray, points: np.ndarray) -> None:
        """
        Zero the polygon given by its (N, 2) whole-pixel vertices in the mask.
        """
        limit = self.MASK_COORD_LIMIT
        if np.abs(points).max() > limit:
            points = clip_polygon(points, -limit, limit)
            if len(points) < 3:
                return
        cv2.fillPoly(mask, [points.astype(np.int32)], 0)

    def _normalize_polygon_masks(self, polygons) -> list[np.ndarray]:
        """
        Normalize polygon input to a list of arrays with shape (N_vertices, 2).
        """
        if isinstance(polygons, np.ndarray):
            if polygons.ndim == 1:
                polygons = [polygons]
            elif polygons.ndim == 2 and polygons.shape[1] == 2:
                polygons = [polygons]
            elif polygons.ndim == 2:
                polygons = [row for row in polygons]
            elif polygons.ndim == 3 and polygons.shape[2] == 2:
                polygons = [poly for poly in polygons]
            else:
                raise ValueError("Invalid polygon input shape.")

        normalized_polygons = []
        for polygon in polygons:
            points = np.asarray(polygon, dtype=np.float32)
            if points.ndim == 1:
                if points.size < 6 or points.size % 2 != 0:
                    raise ValueError("Polygon rows must contain at least 3 (x, y) points.")
                points = points.reshape(-1, 2)
            elif points.ndim != 2 or points.shape[1] != 2:
                raise ValueError("Each polygon must be shape (N, 2) or flattened [x1, y1, ..., xN, yN].")

            if points.shape[0] < 3:
                raise ValueError("Polygons must have at least 3 vertices.")
            normalized_polygons.append(points)

        return normalized_polygons

    @timer(PROFILING)
    def warp_cur_frame(self) -> Union[np.ndarray, None]:
        """
        Warp the frame last passed to stabilize() onto the reference frame.

        Returns:
            The warped frame, the input frame unchanged if no matrix is available yet, or None if
                there is no current frame.
        """
        return self.warp_frame(self.cur_frame)

    def warp_frame(self, frame: np.ndarray) -> Union[np.ndarray, None]:
        """
        Warp a frame onto the reference frame with the current transformation matrix.

        Returns:
            The warped frame, at the reference frame's size; the input frame unchanged if no matrix
                is available yet; None if frame is None.

        Raises:
            RuntimeError: If no reference frame has been set.
        """
        if frame is None:
            return None
        if self.w is None or self.h is None:
            raise RuntimeError("Reference frame is not set; call set_ref_frame() first.")
        if self.cur_trans_matrix is None:
            self.logger.warning("Transformation matrix is None.")
            return frame
        if self.gpu:
            self._gpu_warp_buf.upload(frame, self.gpu_stream)
            warped = self.warper(self._gpu_warp_buf, self.cur_trans_matrix, (self.w, self.h), stream=self.gpu_stream)
            warped = warped.download(stream=self.gpu_stream)
            self.gpu_stream.waitForCompletion()
            return warped
        return self.warper(frame, self.cur_trans_matrix, (self.w, self.h))

    def transform_cur_boxes(self, out_box_format: str = 'xywh') -> Union[np.ndarray, None]:
        """
        Map the boxes last passed to stabilize() into the reference frame.

        The boxes must be in 'xywh', 'xywha', or 'four' format.

        Args:
            out_box_format: 'xywh', 'xywha', or 'four'.

        Returns:
            The transformed boxes, or None if there are none (including when mask_use is False).
        """
        return self.transform_boxes(self.cur_boxes, self.cur_trans_matrix, self.cur_box_format, out_box_format)

    def transform_boxes(
        self, boxes: np.ndarray, trans_matrix: np.ndarray, in_box_format: str = 'xywh', out_box_format: str = 'xywh'
    ) -> Union[np.ndarray, None]:
        """
        Transform boxes with a given matrix, of the configured transformation_type.

        Args:
            boxes: Boxes to transform, one per row.
            trans_matrix: 3x3 homography or 2x3 affine matrix.
            in_box_format: 'xywh', 'xywha', or 'four'.
            out_box_format: 'xywh', 'xywha', or 'four'. 'xywha' is approximate under non-uniform
                scaling, so 'four' is preferred.

        Returns:
            The transformed boxes in out_box_format; boxes unchanged if trans_matrix is None; None
                if boxes is None.
        """
        if boxes is None:
            return None
        if trans_matrix is None:
            return boxes

        # Convert input format to four-point format for transformation
        if in_box_format == 'xywh':
            boxes_four = xywh2four(boxes)
        elif in_box_format == 'xywha':
            boxes_four = xywha2four(boxes)
        elif in_box_format == 'four':
            boxes_four = boxes
        else:
            self.logger.error(f"Unsupported input box format: {in_box_format}")
            return boxes

        # Transform the four corner points
        boxes_reshaped = np.array([boxes_four]).reshape(-1, 1, 2)
        if self.transformation_type == 'projective':
            boxes_transformed = cv2.perspectiveTransform(boxes_reshaped, trans_matrix)
        elif self.transformation_type == 'affine':
            boxes_transformed = cv2.transform(boxes_reshaped, trans_matrix)

        boxes_transformed = boxes_transformed.reshape(-1, 8)

        # Convert to output format
        if out_box_format == 'xywh':
            return four2xywh(boxes_transformed)
        elif out_box_format == 'four':
            return boxes_transformed
        elif out_box_format == 'xywha':
            # For xywha output, we need to compute angle from transformed corners
            # This is an approximation - we compute the angle from the first two corners
            self.logger.warning(
                "Converting to 'xywha' format after transformation may lose precision for non-uniform scaling. "
                "Consider using 'four' format."
            )
            return self._four2xywha(boxes_transformed)
        else:
            self.logger.error(f"Unsupported output box format: {out_box_format}")
            return boxes_transformed

    def get_cur_frame(self) -> Union[np.ndarray, None]:
        """
        Return the frame last passed to stabilize(), or None.
        """
        return self.cur_frame

    def get_cur_boxes(self) -> Union[np.ndarray, None]:
        """
        Return the boxes last passed to stabilize(), or None (always None when mask_use is False).
        """
        return self.cur_boxes

    def get_cur_trans_matrix(self) -> Union[np.ndarray, None]:
        """
        Return the current-to-reference matrix (3x3 projective or 2x3 affine), or None before the
        first successful estimation.
        """
        return self.cur_trans_matrix

    def get_cur_inliers_count(self) -> Union[int, None]:
        """
        Return the number of inliers behind the current matrix, or None if estimation failed or
        has not run.
        """
        return self.cur_inliers_count

    def get_cur_num_matches(self) -> Union[int, None]:
        """
        Return the number of filtered matches (point pairs) passed to the estimator, the
        denominator of the inlier ratio, or None before the first stabilize().
        """
        return len(self.cur_inliers) if self.cur_inliers is not None else None

    def get_cur_matches(self) -> Union[tuple, None]:
        """
        Return the point correspondences behind the current matrix and the estimator's inlier mask.

        The result is `(cur_pts, ref_pts, inlier_mask)`: two float32 arrays of shape (N, 2) holding
        the N filtered matches handed to the estimator, in full-resolution pixel coordinates of the
        current and the reference frame whatever downsample_ratio is, and a bool array of shape (N,)
        that is True for the inliers, so `inlier_mask.sum() == get_cur_inliers_count()`. Row i of
        `cur_pts` corresponds to row i of `ref_pts`. The arrays are copies, safe to modify.

        Returns None before the first stabilize() and whenever the last estimation failed, so that
        points are never paired with a fallback matrix (the last known one, or the identity when
        benchmark is True). Like the other get_cur_* methods it describes the last stabilize(), and
        a later set_ref_frame() does not clear it.
        """
        if self._cur_matches is None:
            return None
        cur_pts, ref_pts, inliers = self._cur_matches
        return (
            np.array(cur_pts, dtype=np.float32).reshape(-1, 2),
            np.array(ref_pts, dtype=np.float32).reshape(-1, 2),
            np.asarray(inliers).ravel().astype(bool),
        )

    def get_ref_features(self) -> Union[tuple, None]:
        """
        Return the reference frame's keypoints and descriptors, as the matcher sees them.

        The result is `(pts, desc)`: a float32 array of shape (N, 2) with the keypoint positions in
        full-resolution pixel coordinates whatever downsample_ratio is, and the (N, D) descriptors
        handed to the matcher. Those are float32 for SIFT, KAZE and the learning-based detectors
        (L2), RootSIFT-normalized for 'rsift', and packed uint8 bits for ORB, BRISK and AKAZE
        (Hamming). Keypoints excluded by the mask are absent. Both arrays are copies.

        Returns None before set_ref_frame(), when detection found nothing, and for 'loftr', which
        is detector-free.
        """
        return self._features(self.ref_kpts, self.ref_desc)

    def get_cur_features(self) -> Union[tuple, None]:
        """
        Return the current frame's keypoints and descriptors, as the matcher sees them.

        Same layout and conventions as get_ref_features(), for the frame last passed to
        stabilize(); None before the first stabilize(), when detection found nothing, and for
        'loftr'.
        """
        return self._features(self.cur_kpts, self.cur_desc)

    @staticmethod
    def _features(kpts, desc) -> Union[tuple, None]:
        """
        Copy keypoints and descriptors into (positions, descriptors) arrays, or return None.
        """
        if kpts is None or desc is None or len(kpts) == 0:
            return None
        pts = np.array([kpt.pt for kpt in kpts], dtype=np.float32).reshape(-1, 2)
        return pts, np.array(desc, copy=True)

    def get_cur_num_keypoints(self) -> tuple:
        """
        Return the keypoint counts as (reference, current); either is None if unavailable.
        """
        return (
            len(self.ref_kpts) if self.ref_kpts is not None else None,
            len(self.cur_kpts) if self.cur_kpts is not None else None,
        )

    def get_ransac_reproj_threshold(self) -> float:
        """
        Return the reprojection threshold actually handed to the estimator, in full-resolution pixels.

        Correspondences are rescaled to full resolution before estimation, so the estimator's
        threshold is always a full-resolution distance. With ransac_threshold_space='full' that is
        ransac_epipolar_threshold itself. With 'processed' the configured value is a
        processed-image distance, and rescaling multiplies it by 1 / downsample_ratio, exactly as it
        multiplies the residuals the threshold has to separate. The two agree at downsample_ratio 1.0.
        """
        if self.ransac_threshold_space == 'processed':
            return self.ransac_epipolar_threshold / self.downsample_ratio
        return self.ransac_epipolar_threshold

    def get_basic_info(self) -> dict:
        """
        Return the main settings: detector, matcher, filter, transformation type, CLAHE, and mask use.
        """
        return {
            'detector_name': self.detector_name,
            'matcher_name': self.matcher_name,
            'filter_type': self.filter_type,
            'transformation_type': self.transformation_type,
            'clahe': self.clahe,
            'mask_use': self.mask_use,
        }

    def _four2xywha(self, boxes: np.ndarray) -> np.ndarray:
        """
        Convert boxes from four-point format to xywha format [xc, yc, w, h, angle].
        The angle is computed from the orientation of the box.

        Args:
            boxes: Array of shape (N, 8) in format [x1, y1, x2, y2, x3, y3, x4, y4]

        Returns:
            Array of shape (N, 5) in format [xc, yc, w, h, angle_degrees]
        """
        points = boxes.reshape(-1, 4, 2)

        # Compute center
        x_c = points[:, :, 0].mean(axis=1)
        y_c = points[:, :, 1].mean(axis=1)

        # Compute dimensions and angle
        # Use the first edge (p0 -> p1) to determine the orientation
        dx = points[:, 1, 0] - points[:, 0, 0]
        dy = points[:, 1, 1] - points[:, 0, 1]

        # Compute angle in degrees
        angle = np.degrees(np.arctan2(dy, dx))

        # Compute width and height
        # Width is the distance between p0 and p1 (or p2 and p3)
        # Height is the distance between p1 and p2 (or p3 and p0)
        w = np.sqrt(dx**2 + dy**2)

        dx_h = points[:, 2, 0] - points[:, 1, 0]
        dy_h = points[:, 2, 1] - points[:, 1, 1]
        h = np.sqrt(dx_h**2 + dy_h**2)

        return np.column_stack((x_c, y_c, w, h, angle))

    def _validate_arguments(self):
        """
        Validate the arguments provided during the initialization of the Stabilizer class.
        """
        if self.detector_name not in self.VALID_DETECTORS:
            raise ValueError(f"Invalid detector: {self.detector_name}. Choose from {self.VALID_DETECTORS}")
        missing_binding = self.detector_name in ('brisk', 'kaze', 'akaze') and not hasattr(
            cv2, f'{self.detector_name.upper()}_create'
        )
        if missing_binding:
            raise ValueError(
                f"cv2.{self.detector_name.upper()}_create is unavailable in this OpenCV build (OpenCV >= 5.0 dropped "
                f"the Python bindings for BRISK/KAZE/AKAZE). Install opencv-python<5.0.0, or use detector_name in "
                f"{sorted(set(self.VALID_DETECTORS) - {'brisk', 'kaze', 'akaze'})}."
            )
        if self.gpu and self.detector_name not in self.VALID_GPU_DETECTORS:
            raise ValueError(
                f"detector '{self.detector_name}' has no CUDA implementation; gpu=True supports only "
                f"{sorted(self.VALID_GPU_DETECTORS)}. For deep-learning detectors use device='cuda' instead. "
                f"See docs/cuda.md."
            )
        if self.matcher_name not in self.VALID_MATCHERS:
            raise ValueError(f"Invalid matcher: {self.matcher_name}. Choose from {self.VALID_MATCHERS}")
        if self.matcher_name == 'lightglue' and self.detector_name not in self.LIGHTGLUE_FEATURE_NAMES:
            raise ValueError(
                f"matcher_name='lightglue' is only compatible with detectors {sorted(self.LIGHTGLUE_FEATURE_NAMES)}; "
                f"got detector_name='{self.detector_name}'."
            )
        if self.device not in self.VALID_DEVICES:
            raise ValueError(f"Invalid device: {self.device}. Choose from {self.VALID_DEVICES}")
        if not (0.0 <= self.loftr_confidence <= 1.0):
            raise ValueError("Invalid loftr_confidence. It should be in the range [0.0, 1.0]")
        if self.filter_type not in self.VALID_FILTER_TYPES:
            raise ValueError(f"Invalid filter type: {self.filter_type}. Choose from {self.VALID_FILTER_TYPES}")
        if self.transformation_type not in self.VALID_TRANSFORMATION_TYPES:
            raise ValueError(
                f"Invalid transformation type: {self.transformation_type}. "
                f"Choose from {self.VALID_TRANSFORMATION_TYPES}"
            )
        if self.match_query_frame not in self.VALID_MATCH_QUERY_FRAMES:
            raise ValueError(
                f"Invalid match_query_frame: {self.match_query_frame}. Choose from {self.VALID_MATCH_QUERY_FRAMES}"
            )
        if not isinstance(self.match_bidirectional, bool):
            raise ValueError(f"Invalid match_bidirectional: {self.match_bidirectional!r}. It should be True or False")
        if self.ransac_method not in self.VALID_RANSAC_METHODS_DICT.values():
            raise ValueError(
                f"Invalid RANSAC method: {self.ransac_method}. Choose from {self.describe_ransac_methods()}"
            )
        if self.transformation_type == 'affine' and self.ransac_method not in self.VALID_AFFINE_RANSAC_METHODS:
            supported = self.describe_ransac_methods(self.VALID_AFFINE_RANSAC_METHODS)
            raise ValueError(
                "transformation_type='affine' (cv2.estimateAffinePartial2D) does not support "
                f"ransac_method={self.ransac_method}. Choose from {supported}, or switch to "
                "transformation_type='projective', which supports every method."
            )
        if not (0.0 < self.downsample_ratio <= 1.0):
            raise ValueError("Invalid downsample_ratio. It should be in the range (0.0, 1.0]")
        if not (0 < self.max_features) and isinstance(self.max_features, int):
            raise ValueError("Invalid max_features. It should be greater than 0 and an integer")
        if not (1 <= self.ref_multiplier):
            raise ValueError("Invalid ref_multiplier. It should be greater than or equal to 1")
        if not (0.0 < self.filter_ratio <= 1.0):
            raise ValueError("Invalid filter_ratio. It should be in the range (0.0, 1.0]")
        if not (0 < self.ransac_max_iter) and isinstance(self.ransac_max_iter, int):
            raise ValueError("Invalid ransac_max_iter. It should be greater than 0 and an integer")
        if not (0.0 < self.ransac_epipolar_threshold):
            raise ValueError("Invalid ransac_epipolar_threshold. It should be greater than 0")
        if self.ransac_threshold_space not in self.VALID_RANSAC_THRESHOLD_SPACES:
            raise ValueError(
                f"Invalid ransac_threshold_space: {self.ransac_threshold_space}. "
                f"Choose from {self.VALID_RANSAC_THRESHOLD_SPACES}"
            )
        if not (0.0 < self.ransac_confidence <= 1.0):
            raise ValueError("Invalid ransac_confidence. It should be in the range (0.0, 1.0]")
        if self.gpu:
            device_count = cv2.cuda.getCudaEnabledDeviceCount()
            if not device_count:
                raise ValueError("GPU is enabled but no CUDA-enabled device was found")
            if not (0 <= self.gpu_device_id < device_count):
                raise ValueError(f"Invalid gpu_device_id: {self.gpu_device_id}. Choose from range [0, {device_count})")
