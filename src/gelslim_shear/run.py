import argparse
import os
from pathlib import Path
import tempfile
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import torch
from gelslim_shear.shear_utils.shear_from_gelslim import ShearGenerator
from gelslim_shear.plot_utils.shear_plotter import cv_plot_scalar_field, cv_plot_vector_field, get_channel
from gelslim_shear.plot_utils.wrench_plotter import WrenchHistory
from gelslim_shear.wrench_inference import WrenchPredictor
import torch.nn.functional as F
import cv2
import numpy as np
import time
from skimage.feature import peak_local_max

REFERENCE_IMAGE_PATH = Path(__file__).resolve().with_name('no_shear_image.png')

def square_center_crop(image):
    # 3d image tensor with shape (C, H, W)
    height = image.shape[1]
    width = image.shape[2]
    if height > width:
        start = (height - width)//2
        return image[:, start:start+width, :]
    elif width > height:
        start = (width - height)//2
        return image[:, :, start:start+height]
    else:
        return image
    
def downsample(image, size):
    return F.interpolate(image.unsqueeze(0), size=size, mode='area').squeeze(0)

def center_crop(frame):
    # NumPy frame with shape (H, W) or (H, W, C)
    h, w = frame.shape[:2]
    m = min(h, w)
    sy = (h - m) // 2
    sx = (w - m) // 2
    frame_cropped = frame[sy:sy+m, sx:sx+m]
    return frame_cropped

def prepare_tactile_image(frame_image):
    # Optical flow uses OpenCV/NumPy on CPU; avoid sending frames to a GPU and back.
    frame_image = torch.from_numpy(frame_image).permute(2, 0, 1).float()
    frame_image = square_center_crop(frame_image)
    return downsample(frame_image, (200, 200))


def initialize_reference(cap, shgen, calibrate=False):
    if calibrate:
        print('Calibrating: keep the sensor unloaded while the camera warms up...')
        for _ in range(30):
            ok, reference = cap.read()
            if not ok or reference is None or reference.size == 0:
                raise RuntimeError('Calibration capture failed; the saved reference was not changed.')
        # Replace only after a complete PNG has been written successfully.
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=REFERENCE_IMAGE_PATH.parent, suffix='.png', delete=False) as file:
                temporary_path = Path(file.name)
            if not cv2.imwrite(str(temporary_path), reference):
                raise RuntimeError('Could not save calibration image; the saved reference was not changed.')
            os.replace(temporary_path, REFERENCE_IMAGE_PATH)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        print(f'Saved calibration reference: {REFERENCE_IMAGE_PATH}')
    elif REFERENCE_IMAGE_PATH.exists():
        reference = cv2.imread(str(REFERENCE_IMAGE_PATH), cv2.IMREAD_COLOR)
        if reference is None:
            raise ValueError(f'Cannot read {REFERENCE_IMAGE_PATH}; run with --calibrate to replace it.')
        print(f'Loaded calibration reference: {REFERENCE_IMAGE_PATH}')
    else:
        print('No saved reference; using the first frame. Use --calibrate to save a reference.')
        return
    shgen.update_base_tactile_image(prepare_tactile_image(reference))


def process_shear(frame, frame_image, shgen, elapsed):
    frame_image = prepare_tactile_image(frame_image)
    if shgen.base_tactile_image is None:
        shgen.update_base_tactile_image(frame_image)
    shgen.update_time(elapsed)
    shgen.update_tactile_image(frame_image)
    shgen.update_shear()
    shear_field_tensor = shgen.get_shear_field()

    vf = get_channel(shear_field_tensor, [shgen.channels.index('u'), shgen.channels.index('v')])
    sf = get_channel(shear_field_tensor, shgen.channels.index('div'))
    diff_vf = get_channel(shear_field_tensor, [shgen.channels.index('du'), shgen.channels.index('dv')])

    shear      = cv_plot_vector_field(vf, ch_dim=0, color=(255, 0, 0))
    divergence = cv_plot_scalar_field(sf, max_magnitude=3, colormap=cv2.COLORMAP_JET)
    shear_diff = cv_plot_vector_field(diff_vf, ch_dim=0, color=(0, 0, 255))
    return shear, divergence, shear_diff, sf, vf

def local_moments(window, y0, x0):
    """Estimate mean and covariance of a patch using weighted second moments."""
    H, W = window.shape
    y, x = np.indices((H, W))
    weights = window
    weights_sum = weights.sum()
    if weights_sum == 0:
        # fallback to center and identity covariance if patch is all zero
        return np.array([y0, x0]), np.eye(2)
    mu_y = np.sum(y * weights) / weights_sum
    mu_x = np.sum(x * weights) / weights_sum
    y_c = y - mu_y
    x_c = x - mu_x
    cov_yy = np.sum((y_c ** 2) * weights) / weights_sum
    cov_xx = np.sum((x_c ** 2) * weights) / weights_sum
    cov_xy = np.sum((y_c * x_c) * weights) / weights_sum
    cov = np.array([[cov_yy, cov_xy],
                    [cov_xy, cov_xx]])
    epslon = 1e-6
    cov += epslon * np.eye(2)  # ensure positive definiteness
    return np.array([mu_y + y0, mu_x + x0]), cov

def gaussian_2d(shape, mean, cov, amplitude=1.0):
    y, x = np.indices(shape)
    pos = np.stack([y - mean[0], x - mean[1]], axis=-1)
    inv_cov = np.linalg.inv(cov)
    exponent = np.einsum('...i,ij,...j->...', pos, inv_cov, pos)
    return amplitude * np.exp(-0.5 * exponent)

def parse_field_size(value):
    try:
        height, width = map(int, value.lower().split('x'))
    except ValueError:
        raise argparse.ArgumentTypeError('Use HEIGHTxWIDTH, for example 18x18 or 30x30.') from None
    if height < 2 or width < 2:
        raise argparse.ArgumentTypeError('Both field dimensions must be at least 2.')
    return height, width


def main(camera_index=0, width=640, height=480, display_size=750, field_size=None,
         wrench=False, checkpoint=None, device='auto', history_seconds=10.0, calibrate=False):
    predictor = WrenchPredictor(checkpoint, device) if wrench else None
    if predictor is not None:
        if field_size is not None and field_size != predictor.field_size:
            expected = 'x'.join(map(str, predictor.field_size))
            raise ValueError(f'Checkpoint requires --field-size {expected}. Omit --field-size to select it automatically.')
        field_size = predictor.field_size
        print(f'Wrench checkpoint: {predictor.path}')
        print(f'Wrench PyTorch device: {predictor.device}')
        print('Wrench traces use the ROS output sign convention, without the 2 N deadband.')
    else:
        field_size = field_size or (18, 18)
    print(f'Shear processing: CPU (OpenCV optical flow); field: {field_size[0]}x{field_size[1]}')
    history = WrenchHistory(history_seconds) if predictor is not None else None
    
    shgen = ShearGenerator(method='2', channels=['u', 'v', 'div', 'du', 'dv'], 
                        Farneback_params=(0.5, 3, 45, 3, 5, 1.2, 0), output_size=field_size)
    
    # open the camera
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open camera #{camera_index}")
    else:
        print(f"Camera #{camera_index} opened successfully")

    # (optional) set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    window_name = 'GelFoot'
    display_shape = (display_size, display_size)
    display_scale = display_size / 300
    label_height = round(26 * display_scale)
    try:
        initialize_reference(cap, shgen, calibrate)
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, (3 if predictor is not None else 2) * display_size,
                         2 * (display_size + label_height))
        cv2.moveWindow(window_name, 20, 50)

        frame_id = 0
        started = time.monotonic()
        while True:
            tic = time.time()
            
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # process shear field
            elapsed = time.monotonic() - started
            shear, divergence, shear_diff, sf, vf = process_shear(frame_id, frame, shgen, elapsed)
            frame_id += 1
            if predictor is not None:
                history.append(elapsed, predictor.predict(vf))
            
            frame_cropped = center_crop(frame)
            
            max_magnitude = 3.0
            sf = sf.cpu().numpy()
            clipped = np.clip(sf, -max_magnitude, max_magnitude)
            normed  = ((clipped + max_magnitude) / (2*max_magnitude) * 255).astype(np.float32)
            
            # TODO: tune force threshold in range [0, 255]
            coords = peak_local_max(normed, min_distance=2, threshold_abs=150)
            
            # Resize every view before drawing markers so coordinates agree.
            frame_cropped = cv2.resize(frame_cropped, display_shape, interpolation=cv2.INTER_AREA)
            shear = cv2.resize(shear, display_shape, interpolation=cv2.INTER_AREA)
            shear_diff = cv2.resize(shear_diff, display_shape, interpolation=cv2.INTER_AREA)
            divergence = cv2.resize(divergence, display_shape, interpolation=cv2.INTER_NEAREST)

            # Match the cell centers used by the vector-field plotter.
            field_height, field_width = normed.shape
            for (y0, x0) in coords:
                point = (int((x0 + 0.5) * display_size / field_width),
                         int((y0 + 0.5) * display_size / field_height))
                for image, color in ((divergence, (255, 0, 0)),
                                     (frame_cropped, (0, 0, 255)),
                                     (shear, (0, 0, 255))):
                    cv2.drawMarker(image, point, color=color,
                                   markerType=cv2.MARKER_CROSS,
                                   markerSize=max(1, round(20 * display_size / 600)),
                                   thickness=max(1, round(5 * display_size / 600)))

            # Add labels above the images, preserving the full camera view.
            panels = []
            for title, image in (('Cropped Original', frame_cropped),
                                 ('Divergence', divergence),
                                 ('Shear', shear),
                                 ('Shear Difference', shear_diff)):
                header = np.full((label_height, display_size, 3), 32, dtype=np.uint8)
                cv2.putText(header, title, (round(8 * display_scale), round(18 * display_scale)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5 * display_scale,
                            (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(np.vstack((header, image)))
            dashboard = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
            if history is not None:
                dashboard = np.hstack((dashboard, history.render(display_size, dashboard.shape[0])))
            cv2.imshow(window_name, dashboard)

            toc = time.time()
            # print(f"Processed in {toc - tic:.3f} seconds")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

def positive_seconds(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('History duration must be positive and finite.')
    return number


def display_pixels(value):
    number = int(value)
    if number < 200:
        raise argparse.ArgumentTypeError('Display size must be at least 200 pixels.')
    return number


def build_parser():
    parser = argparse.ArgumentParser(description='Display live GelFoot shear fields and optional wrench history.')
    parser.add_argument('--field-size', type=parse_field_size, default=None,
                        metavar='HEIGHTxWIDTH',
                        help='Shear resolution: default 18x18, or the checkpoint size with --wrench (30x30).')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--wrench', action='store_true', help='Enable wrench inference and history plots.')
    mode.add_argument('--no-wrench', dest='wrench', action='store_false', help='Show only shear images (default).')
    parser.set_defaults(wrench=False)
    parser.add_argument('--checkpoint', help='Path to a .pth state dictionary; default: repository checkpoints/.')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto',
                        help='Wrench inference device; auto checks CUDA, then Apple MPS, then CPU.')
    parser.add_argument('--history-seconds', type=positive_seconds, default=10.0,
                        help='Duration of rolling wrench history (default: 10 seconds).')
    parser.add_argument('--display-size', type=display_pixels, default=750,
                        help='Image tile width/height in pixels (default: 750).')
    parser.add_argument('--camera-index', type=int, default=0, help='OpenCV camera index (default: 0).')
    parser.add_argument('--calibrate', action='store_true',
                        help='Capture an unloaded reference after 30 warm-up frames and overwrite no_shear_image.png beside run.py.')
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.checkpoint and not args.wrench:
        parser.error('--checkpoint requires --wrench.')
    try:
        main(**vars(args))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
