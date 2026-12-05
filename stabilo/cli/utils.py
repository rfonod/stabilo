# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

import argparse
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from stabilo import Stabilizer
from stabilo.utils import detect_delimiter, load_config

MACOS, LINUX, WINDOWS = (platform.system() == x for x in ['Darwin', 'Linux', 'Windows'])

# Maps CLI encoding names to stabilo box_format strings
ENCODING_TO_BOX_FORMAT = {
    'yolo': 'xywh',
    'pascal': 'xywh',
    'coco': 'xywh',
    'xywha': 'xywha',
    'four': 'four',
    'polygon': 'polygon',
    'circle': 'circle',
}

# Number of data columns per box, keyed by CLI encoding name (None = variable, read all)
ENCODING_NUM_COLS = {
    'yolo': 4,
    'pascal': 4,
    'coco': 4,
    'xywha': 5,
    'four': 8,
    'polygon': None,
    'circle': 3,
}


class StabiloHelpFormatter(argparse.HelpFormatter):
    """
    Wrap prose (argument group descriptions) to the terminal width, but leave pre-formatted
    multi-line blocks such as the examples epilog exactly as written.
    """

    def _fill_text(self, text, width, indent):
        if '\n' in text.strip():
            return ''.join(indent + line for line in text.splitlines(keepends=True))
        return super()._fill_text(text, width, indent)


def add_stabilo_config_arguments(parser):
    """
    Register the Stabilizer configuration flags shared by the 'video' and 'tracks' subcommands.

    The argument groups mirror the sections of stabilo/cfg/default.yaml. Options without a flag
    below (detector-specific weights, LoFTR confidence, warning thresholds) are reachable through
    --custom-config.
    """
    group = parser.add_argument_group(
        "stabilo configuration file",
        "Precedence: built-in defaults < --custom-config file < explicit CLI flags below.",
    )
    group.add_argument("--custom-config", "-cc", type=Path, help="custom stabilo config file (YAML)")

    group = parser.add_argument_group(
        "stabilo: feature detection",
        "'xfeat', 'disk', 'dedode', 'keynet', and 'loftr' are learning-based; they download pretrained "
        "weights on first use, need more memory (lower --downsample-ratio for large frames), and, except "
        "for 'keynet', are upright models that degrade under large in-plane rotation.",
    )
    group.add_argument(
        "--detector-name", "-dn", type=str, choices=Stabilizer.VALID_DETECTORS, help="detector type [default: orb]"
    )
    group.add_argument("--max-features", "-mf", type=int, help="max features to detect [default: 2000]")
    group.add_argument(
        "--ref-multiplier",
        "-rm",
        type=float,
        help="multiplier for max features in reference frame (ref_multiplier x max_features) [default: 2]",
    )

    group = parser.add_argument_group(
        "stabilo: feature matching and filtering",
        "'lightglue' is a learned matcher usable with the 'disk', 'dedode', and 'keynet' detectors; it does "
        "its own filtering. 'loftr' is detector-free and ignores these options entirely.",
    )
    group.add_argument(
        "--matcher-name", "-mn", type=str, choices=Stabilizer.VALID_MATCHERS, help="matcher type [default: bf]"
    )
    group.add_argument(
        "--filter-type",
        "-ft",
        type=str,
        choices=Stabilizer.VALID_FILTER_TYPES,
        help="filter type for the match filter [default: ratio]",
    )
    group.add_argument("--filter-ratio", "-fr", type=float, help="filter ratio for the match filter [default: 0.9]")
    group.add_argument(
        "--match-query-frame",
        "-mqf",
        type=str,
        choices=Stabilizer.VALID_MATCH_QUERY_FRAMES,
        help="frame whose descriptors are matched against the other's [default: reference]",
    )
    group.add_argument(
        "--match-bidirectional",
        "-mb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also match in the opposite direction and keep only the matches that survive the filter both "
        "ways [default: False]",
    )

    affine_methods = ", ".join(Stabilizer.describe_ransac_methods(Stabilizer.VALID_AFFINE_RANSAC_METHODS))
    group = parser.add_argument_group(
        "stabilo: transformation estimation",
        "'projective' works with every --ransac-method; 'affine' (cv2.estimateAffinePartial2D) accepts only "
        f"{affine_methods} and is rejected with any other method. The epipolar threshold is measured in "
        "full-resolution pixels unless --ransac-threshold-space says otherwise, so a value tuned at one "
        "--downsample-ratio does not transfer to another.",
    )
    group.add_argument(
        "--transformation-type",
        "-tt",
        type=str,
        choices=Stabilizer.VALID_TRANSFORMATION_TYPES,
        help="transformation type [default: projective]",
    )
    group.add_argument(
        "--ransac-method",
        "-r",
        type=int,
        choices=sorted(Stabilizer.RANSAC_METHOD_NAMES),
        metavar="METHOD",
        help="RANSAC method: "
        + ", ".join(f"{method} {name}" for method, name in sorted(Stabilizer.RANSAC_METHOD_NAMES.items()))
        + " [default: 38 (MAGSAC++)]",
    )
    group.add_argument(
        "--ransac-epipolar-threshold", "-ret", type=float, help="RANSAC epipolar threshold [default: 2.0]"
    )
    group.add_argument(
        "--ransac-threshold-space",
        "-rts",
        type=str,
        choices=Stabilizer.VALID_RANSAC_THRESHOLD_SPACES,
        help="pixels the epipolar threshold is measured in: 'full' (full resolution) or 'processed' "
        "(downsampled image, i.e. divided by the downsample ratio before estimation) [default: full]",
    )
    group.add_argument("--ransac-max-iter", "-rmi", type=int, help="RANSAC maximum iterations [default: 5000]")
    group.add_argument("--ransac-confidence", "-rc", type=float, help="RANSAC confidence [default: 0.999999]")

    group = parser.add_argument_group("stabilo: image pre-processing")
    group.add_argument(
        "--clahe",
        "-c",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="apply CLAHE to grayscale images [default: False]",
    )
    group.add_argument(
        "--downsample-ratio",
        "-dr",
        type=float,
        help="detect on frames resized by this factor, then rescale keypoints [default: 0.5]",
    )
    group.add_argument("--mask-margin-ratio", "-mmr", type=float, help="mask margin ratio [default: 0.15]")

    group = parser.add_argument_group(
        "stabilo: hardware acceleration",
        "--gpu is OpenCV CUDA acceleration for the classical detectors (currently 'orb' only, and it needs a "
        "CUDA-enabled OpenCV build, see docs/cuda.md). --device selects the torch device for the learning-based "
        "detectors and matchers. The two are independent and cannot be combined.",
    )
    group.add_argument(
        "--gpu",
        "-g",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="use CUDA GPU acceleration [default: False]",
    )
    group.add_argument("--gpu-device-id", "-gid", type=int, help="CUDA device index when --gpu is set [default: 0]")
    group.add_argument(
        "--device",
        "-dv",
        type=str,
        choices=Stabilizer.VALID_DEVICES,
        help="torch device for the learning-based detectors [default: auto]",
    )

    return parser


def separate_cli_arguments(cli_args, logger=None):
    """
    Get the command-line arguments and the corresponding keyword arguments for Stabilizer.

    Precedence (lowest to highest): stabilo/cfg/default.yaml < --custom-config file < explicit CLI flags.

    The namespace also holds the subcommand's own options (the input path, --save, the
    visualization flags, argparse's own `func`), which are not Stabilizer parameters. They are
    filtered out here against `Stabilizer.configurable_keys()`; forwarded, they would be
    reported as unrecognized arguments on every invocation. A `--custom-config` file is not
    filtered, since a typo in a user's configuration is what that report exists to surface.
    A missing --custom-config file is logged to `logger`, when given, and exits with status 1.
    """
    args = argparse.Namespace(**vars(cli_args))
    configurable = Stabilizer.configurable_keys()
    explicit_kwargs = {k: v for k, v in drop_none_values(vars(cli_args)).items() if k in configurable}

    kwargs = {}
    if args.custom_config:
        try:
            kwargs.update(load_config(args.custom_config))
        except FileNotFoundError as e:
            if logger is not None:
                logger.error(e)
            sys.exit(1)
    explicit_kwargs.pop('viz', None)
    kwargs.update(explicit_kwargs)

    if args.no_mask:
        kwargs['mask_use'] = False
    if hasattr(args, 'save_viz') and (args.viz or args.save_viz):
        kwargs['viz'] = True

    return args, kwargs


def drop_none_values(kwargs):
    """
    Drop None values from a dictionary.
    """
    return {k: v for k, v in kwargs.items() if v is not None}


def load_tracks(args, logger):
    """
    Read the tracks containing bounding boxes from a file.
    """
    tracks_filepath = args.tracks or args.input.parent / f'{args.input.stem}.txt'

    if not tracks_filepath.exists():
        logger.error(f'{tracks_filepath} not found. Ensure a tracks file containing bboxes exists for {args.input}.')
        sys.exit(1)

    try:
        delimiter = detect_delimiter(tracks_filepath)
        tracks = np.loadtxt(tracks_filepath, delimiter=delimiter, ndmin=2)
    except Exception as e:
        logger.error(f'Error reading {tracks_filepath}: {e}')
        sys.exit(1)
    else:
        logger.info(f'Loaded tracks from {tracks_filepath}.')
    return tracks


def load_exclusion_masks(args, logger):
    """
    Read the exclusion masks from a file. Supports all mask encodings: yolo, pascal, coco,
    xywha, four, polygon, and circle.
    """
    if args.no_mask:
        logger.info('Exclusion masks disabled.')
        return None

    mask_filepath = args.mask_path or args.input.parent / f'{args.input.stem}.txt'
    if not mask_filepath.exists():
        logger.error(f'{mask_filepath} not found. Ensure you have a mask file for {args.input} or use --no-mask')
        sys.exit(1)

    try:
        delimiter = detect_delimiter(mask_filepath)
        masks = np.loadtxt(mask_filepath, delimiter=delimiter, ndmin=2)
        boxes = get_boxes(
            masks,
            args.mask_frame_idx,
            args.mask_start_idx,
            args.mask_enc,
            logger,
            end_idx=getattr(args, 'mask_end_idx', None),
        )
    except Exception as e:
        logger.error(f'Error reading {mask_filepath}: {e}')
        sys.exit(1)
    else:
        logger.info(f'Loaded {len(boxes)} exclusion masks.')
    return boxes


def get_boxes_from_tracks(tracks, args, logger):
    """
    Get the bounding boxes from the tracks.
    """
    return get_boxes(
        tracks,
        args.boxes_frame_idx,
        args.boxes_start_idx,
        args.boxes_enc,
        logger,
        end_idx=getattr(args, 'boxes_end_idx', None),
    )


def get_boxes(data, frame_col_idx, start_idx, encoding, logger, end_idx=None):
    """
    Extract bounding-box columns from a raw data array.

    The number of box columns is determined by `encoding`. For 'polygon', all columns
    from `start_idx` to the end of the row are read by default (variable width); supply
    `end_idx` (exclusive) to restrict the range when the polygon data does not span to
    the last column. `end_idx` also overrides the fixed column count for any other format.
    For 'pascal' and 'coco', the four columns are converted to centre-x/y/w/h (YOLO)
    format in-place.
    """
    num_cols = ENCODING_NUM_COLS[encoding]
    try:
        if end_idx is not None:
            box_cols = list(range(start_idx, end_idx))
        elif num_cols is None:
            box_cols = list(range(start_idx, data.shape[1]))
        else:
            box_cols = list(range(start_idx, start_idx + num_cols))
        boxes = data[:, [frame_col_idx] + box_cols]
        if encoding == 'pascal':
            logger.warning('Pascal VOC encoding is not supported. Converting to YOLO format.')
            boxes[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2
            boxes[:, 2] = (boxes[:, 2] + boxes[:, 4]) / 2
            boxes[:, 3] -= boxes[:, 1]
            boxes[:, 4] -= boxes[:, 2]
        elif encoding == 'coco':
            logger.warning('COCO encoding is not supported. Converting to YOLO format.')
            boxes[:, 1] += boxes[:, 3] / 2
            boxes[:, 2] += boxes[:, 4] / 2
    except Exception as e:
        logger.error(f'Error getting bounding boxes: {e}')
        sys.exit(1)
    return boxes


def get_boxes_for_frame(boxes, frame_num):
    """
    Get the exclusion masks (bounding boxes) for a specific frame.
    """
    if boxes is None:
        return None
    return boxes[boxes[:, 0].astype(int) == frame_num, 1:]


def initialize_read_streams(args, logger):
    """
    Initialize video reader and get video properties.
    """
    if not args.input.exists():
        logger.error(f'File {args.input} not found.')
        sys.exit(1)

    reader = cv2.VideoCapture(str(args.input))
    if not reader.isOpened():
        logger.error(f'Failed to open {args.input}.')
        sys.exit(1)

    frame_count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = reader.get(cv2.CAP_PROP_FPS)  # int() might be required, floats might produce error in MP4 codec

    return reader, frame_count, w, h, fps


def initialize_write_streams(args, w, h, fps, logger):
    """
    Initialize video writers for the stabilized video and the visualization.
    """
    writer_vid, writer_viz = None, None
    if args.save or args.save_viz:
        fourcc = 'avc1' if MACOS else 'WMV2' if WINDOWS else 'mp4v'
        suffix = 'mp4' if MACOS else 'avi' if WINDOWS else 'mp4'

        if args.output:
            output_path = args.output
            output_path.mkdir(parents=True, exist_ok=True)
        else:
            output_path = args.input.parent

        if args.save:
            output_vid_filepath = output_path / f"{args.input.stem}_stab.{suffix}"
            if output_vid_filepath.exists():
                logger.warning(f'File {output_vid_filepath} already exists. Overwriting it.')
            writer_vid = cv2.VideoWriter(str(output_vid_filepath), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))

        if args.save_viz:
            output_viz_filepath = output_path / f"{args.input.stem}_viz.{suffix}"
            if output_viz_filepath.exists():
                logger.warning(f'File {output_viz_filepath} already exists. Overwriting it.')
            writer_viz = cv2.VideoWriter(str(output_viz_filepath), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))

    return writer_vid, writer_viz


def initialize_track_write_stream(args, w, h, fps, logger):
    """
    Initialize video writer for the track visualization.
    """
    writer_track = None
    if args.save_viz:
        fourcc = 'avc1' if MACOS else 'WMV2' if WINDOWS else 'mp4v'
        suffix = 'mp4' if MACOS else 'avi' if WINDOWS else 'mp4'

        if args.output:
            output_path = args.output
            output_path.mkdir(parents=True, exist_ok=True)
        else:
            output_path = args.input.parent

        output_filepath = output_path / f"{args.input.stem}_track.{suffix}"
        if output_filepath.exists():
            logger.warning(f'File {output_filepath} already exists. Overwriting it.')
        writer_track = cv2.VideoWriter(str(output_filepath), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))

    return writer_track


def initialize_progress_bar(args, frame_count):
    """
    Initialize the progress bar.
    """
    return tqdm(total=frame_count, desc=f'Stabilizing {args.input}', unit='frames', leave=True, colour='green')


def close_streams(args, reader, pbar, writer_vid=None, writer_viz=None, writer_track=None):
    """
    Close video reader, progress bar, video writers, and visualization window.
    """
    reader.release()
    pbar.close()
    if writer_vid is not None:
        writer_vid.release()
    if writer_viz is not None:
        writer_viz.release()
    if writer_track is not None:
        writer_track.release()
    if args.viz:
        cv2.destroyAllWindows()


def draw_boxes(img, boxes, color=(0, 255, 0), box_format='xywh', line_type=cv2.LINE_AA):
    """
    Draw bounding boxes on an image. Supports formats: 'xywh' (and legacy aliases 'yolo',
    'pascal', 'coco'), 'xywha', 'four', 'polygon', and 'circle'.
    """
    if boxes is None:
        return img
    for box in boxes:
        if box_format in ('xywh', 'yolo', 'pascal', 'coco'):
            x_c, y_c, w, h = box[0], box[1], box[2], box[3]
            pt1 = (int(x_c - w / 2), int(y_c - h / 2))
            pt2 = (int(x_c + w / 2), int(y_c + h / 2))
            cv2.rectangle(img, pt1, pt2, color, 2, line_type)
        elif box_format == 'xywha':
            x_c, y_c, w, h, angle = box[0], box[1], box[2], box[3], box[4]
            rect = ((float(x_c), float(y_c)), (float(w), float(h)), float(-angle))
            pts = cv2.boxPoints(rect)
            cv2.drawContours(img, [np.int32(pts)], 0, color, 2, line_type)
        elif box_format == 'four':
            pts = np.int32(np.array(box).reshape(4, 2))
            cv2.drawContours(img, [pts], 0, color, 2, line_type)
        elif box_format == 'polygon':
            pts = np.int32(np.array(box).reshape(-1, 2))
            cv2.drawContours(img, [pts], 0, color, 2, line_type)
        elif box_format == 'circle':
            x_c, y_c, r = box[0], box[1], box[2]
            cv2.circle(img, (int(x_c), int(y_c)), max(1, int(r)), color, 2, line_type)
    return img


def draw_text(img, text, font=cv2.FONT_HERSHEY_PLAIN, pos=(0, 0), scale=7, thickness=5, color_fg=(0, 255, 0)):
    """
    Draw text on an image.
    """
    x, y = pos
    color_bg = (0, 0, 0)
    text_size, _ = cv2.getTextSize(text, font, scale, thickness)
    overlay = img.copy()
    cv2.rectangle(overlay, pos, (x + text_size[0], y + text_size[1]), color_bg, -1)
    alpha = 0.6
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.putText(img, text, (x, y + text_size[1] + scale - 1), font, scale, color_fg, thickness)
