"""Record the station's wrist view while serving fresh frames to the vision controller."""

import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from sim_deploy import Camera


class RecordingCamera:
    def __init__(self, index, path):
        import av

        self.camera = Camera(index)
        self.size = self.camera.size
        self.lock = threading.Condition()
        self.stop = threading.Event()
        self.error = None
        self.sequence = 0
        self.latest = None
        self.path = Path(path)
        self.worker = threading.Thread(target=self._record, args=(av,), daemon=True)
        self.worker.start()
        try:
            # This wrist camera starts overexposed after reopening the USB stream.
            # Wait for the exposure to settle before classifying the first cup view.
            start = time.monotonic()
            levels = []
            while time.monotonic() - start < 3.5:
                image = self.frame()
                levels.append(float(image[::12, ::12].mean()))
                if time.monotonic() - start > 1.3 and len(levels) >= 5 and np.ptp(levels[-5:]) <= 3:
                    break
        except BaseException:
            self.close()
            raise

    def _record(self, av):
        try:
            with av.open(str(self.path), 'w') as container:
                stream = container.add_stream('libx264', rate=12)
                stream.width, stream.height = self.size
                stream.pix_fmt = 'yuv420p'
                stream.options = {'preset': 'ultrafast', 'tune': 'zerolatency'}
                clock = Fraction(1, 1000)
                stream.time_base = stream.codec_context.time_base = clock
                start = time.monotonic()
                next_sample = start
                while not self.stop.is_set():
                    ok, image = self.camera.capture.read()
                    if not ok:
                        raise RuntimeError('Lost the wrist camera video stream')
                    stamp = time.monotonic()
                    with self.lock:
                        self.latest = image
                        self.sequence += 1
                        self.lock.notify_all()
                    if stamp >= next_sample:
                        frame = av.VideoFrame.from_ndarray(image, format='bgr24')
                        frame.time_base = clock
                        frame.pts = round(1000 * (stamp - start))
                        for packet in stream.encode(frame):
                            container.mux(packet)
                        next_sample = stamp + 1 / 12
                for packet in stream.encode():
                    container.mux(packet)
        except Exception as exc:
            with self.lock:
                self.error = exc
                self.lock.notify_all()

    def frame(self):
        with self.lock:
            previous = self.sequence
            ready = self.lock.wait_for(lambda: self.sequence > previous or self.error is not None,
                                       timeout=4.)
            if self.error is not None:
                raise RuntimeError(f'Wrist camera recorder failed: {self.error}') from self.error
            if not ready:
                raise RuntimeError('Timed out waiting for a fresh wrist frame')
            return self.latest.copy()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=3.)
        self.camera.close()
        if self.worker.is_alive():
            self.worker.join(timeout=1.)
        if self.worker.is_alive() or self.error is not None:
            raise RuntimeError(f'Wrist recording did not finalize cleanly: {self.path}') from self.error
