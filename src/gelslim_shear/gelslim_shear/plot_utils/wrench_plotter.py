"""Draw a rolling force/torque history directly into the OpenCV dashboard."""

from collections import deque

import cv2
import numpy as np


class WrenchHistory:
    def __init__(self, seconds=10.0):
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError('History duration must be positive and finite.')
        self.seconds = seconds
        self.samples = deque(maxlen=10000)

    def append(self, timestamp, wrench):
        values = np.asarray(wrench, dtype=np.float32)
        if values.shape != (6,) or not np.isfinite(values).all() or not np.isfinite(timestamp):
            raise ValueError('History requires a finite timestamp and six finite wrench values.')
        self.samples.append((timestamp, values.copy()))
        while self.samples and self.samples[0][0] < timestamp - self.seconds:
            self.samples.popleft()

    def render(self, width, height):
        """Return BGR pixels with two plots, each containing the X/Y/Z traces."""
        canvas = np.full((height, width, 3), 248, dtype=np.uint8)
        scale = width / 750
        heading_scale = width / 300
        heading_height = round(26 * heading_scale)
        colors = ((210, 100, 35), (65, 155, 50), (50, 65, 215))

        def text(label, x, y, color=(45, 45, 45), size=0.55):
            cv2.putText(canvas, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                        size * scale, color, max(1, round(scale)), cv2.LINE_AA)

        if self.samples:
            times = np.array([sample[0] for sample in self.samples])
            values = np.stack([sample[1] for sample in self.samples])
            end = max(self.seconds, times[-1])
        else:
            times, values = np.empty(0), np.empty((0, 6))
            end = self.seconds
        start = end - self.seconds
        for group, (title, unit) in enumerate((('Force', 'N'), ('Torque', 'N m'))):
            offset = group * (height // 2)
            left, right = round(100 * scale), width - round(30 * scale)
            top = offset + round(135 * scale)
            bottom = (group + 1) * (height // 2) - round(70 * scale)
            data = values[:, group * 3:group * 3 + 3]
            total = f'{np.linalg.norm(data[-1].astype(np.float64)):.3f}' if len(data) else '--'
            heading = f'{title} ({unit}) | Norm: {total}'
            heading_font = 0.5 * heading_scale
            padding = round(8 * heading_scale)
            text_width = cv2.getTextSize(heading, cv2.FONT_HERSHEY_SIMPLEX, heading_font, 1)[0][0]
            if text_width > width - 2 * padding:
                heading_font *= (width - 2 * padding) / text_width
            # Match the image panels' header height, background, and typography.
            canvas[offset:offset + heading_height] = 32
            cv2.putText(canvas, heading,
                        (padding, offset + round(18 * heading_scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, heading_font,
                        (255, 255, 255), 1, cv2.LINE_AA)
            for axis, color in enumerate(colors):
                latest = f'{data[-1, axis]:.3f}' if len(data) else '--'
                text(f'{"XYZ"[axis]}: {latest}', (20 + 240 * axis) * scale,
                     offset + 100 * scale, color)
            magnitude = float(np.abs(data).max()) if len(data) else 0.0
            limit = max(1.1 * magnitude, 0.1 if group == 0 else 0.01)
            low, high = -limit, limit
            for tick in np.linspace(low, high, 5):
                y = round(bottom - (tick - low) / (high - low) * (bottom - top))
                cv2.line(canvas, (left, y), (right, y), (220, 220, 220), 1)
                text(f'{tick:.2g}', 8 * scale, y + 5 * scale)
            for tick in np.linspace(start, end, 5):
                x = round(left + (tick - start) / self.seconds * (right - left))
                cv2.line(canvas, (x, top), (x, bottom), (220, 220, 220), 1)
                text(f'{tick:.1f}', x - 14 * scale, bottom + 25 * scale)
            cv2.rectangle(canvas, (left, top), (right, bottom), (100, 100, 100), 1)
            text('Time (s)', (left + right) / 2 - 40 * scale, bottom + 52 * scale)
            if len(times):
                xs = left + (times - start) / self.seconds * (right - left)
                for axis, color in enumerate(colors):
                    ys = bottom - (data[:, axis] - low) / (high - low) * (bottom - top)
                    points = np.column_stack((xs, ys)).round().astype(np.int32)
                    cv2.polylines(canvas, [points], False, color,
                                  max(1, round(2 * scale)), cv2.LINE_AA)
                    cv2.circle(canvas, tuple(points[-1]), max(1, round(3 * scale)), color, -1)
        return canvas
