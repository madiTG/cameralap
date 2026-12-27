import time
import unittest
from unittest import mock

import cv2
import numpy as np

from cameralap import camera as camera_module
from cameralap.camera_controls import (
    ALL_SPECS,
    BY_KEY,
    KIND_SCALE,
    KIND_TOGGLE,
    backend_kind,
    camera_prop_id,
    clamp_scale_value,
    decode_toggle,
    exposure_range,
    format_control_value,
    spec_for_backend,
    toggle_candidates,
)


class FakeVideoCapture:
    instances = []

    def __init__(self, index, backend):
        self.index = index
        self.backend = backend
        self.opened = True
        self.released = False
        self.unsupported = set()
        self.props = {
            cv2.CAP_PROP_ZOOM: 100.0,
            cv2.CAP_PROP_FOCUS: 250.0,
            cv2.CAP_PROP_EXPOSURE: -5.0,
            cv2.CAP_PROP_AUTO_EXPOSURE: 0.75,
            cv2.CAP_PROP_GAIN: 40.0,
            cv2.CAP_PROP_WB_TEMPERATURE: 4600.0,
            cv2.CAP_PROP_AUTO_WB: 1.0,
            cv2.CAP_PROP_BRIGHTNESS: 10.0,
            cv2.CAP_PROP_CONTRAST: 32.0,
            cv2.CAP_PROP_SATURATION: 64.0,
            cv2.CAP_PROP_SHARPNESS: 40.0,
            cv2.CAP_PROP_GAMMA: 100.0,
            cv2.CAP_PROP_AUTOFOCUS: 1.0,
        }
        FakeVideoCapture.instances.append(self)

    def isOpened(self):
        return self.opened

    def getBackendName(self):
        return "DSHOW"

    def set(self, prop, value):
        if prop in self.unsupported:
            return False
        if prop == cv2.CAP_PROP_AUTO_EXPOSURE and float(value) not in (0.25, 0.75):
            return False
        self.props[prop] = float(value)
        return True

    def get(self, prop):
        if prop in self.unsupported:
            return 0.0
        return self.props.get(prop, 0.0)

    def read(self):
        time.sleep(0.004)
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class CameraControlSpecTests(unittest.TestCase):
    def test_specs_have_unique_keys_and_existing_properties(self):
        keys = [spec.key for spec in ALL_SPECS]
        self.assertEqual(len(keys), len(set(keys)))
        for spec in ALL_SPECS:
            self.assertIsNotNone(camera_prop_id(spec), spec.prop_name)
            self.assertIn(spec.kind, (KIND_SCALE, KIND_TOGGLE))

    def test_backend_kind(self):
        self.assertEqual(backend_kind("V4L2"), "v4l2")
        self.assertEqual(backend_kind("DSHOW"), "dshow")
        self.assertEqual(backend_kind("MSMF"), "msmf")
        self.assertEqual(backend_kind(""), "other")

    def test_exposure_range_and_format_per_backend(self):
        self.assertEqual(exposure_range("DSHOW"), (-13.0, 0.0, 1.0, -5.0))
        self.assertEqual(exposure_range("V4L2")[1], 10000.0)
        self.assertIn("EV", format_control_value("exposure", -5, "DSHOW"))
        self.assertIn("31.2", format_control_value("exposure", -5, "DSHOW"))
        self.assertEqual(format_control_value("exposure", 156, "V4L2"), "15.6 ms")
        self.assertEqual(format_control_value("wb_temperature", 4600, "V4L2"), "4600 K")

    def test_spec_for_backend_changes_exposure_range(self):
        spec = BY_KEY["exposure"]
        dshow = spec_for_backend(spec, "DSHOW")
        v4l2 = spec_for_backend(spec, "V4L2")
        self.assertEqual(dshow.minimum, -13.0)
        self.assertEqual(dshow.maximum, 0.0)
        self.assertEqual(v4l2.minimum, 0.0)
        self.assertEqual(v4l2.maximum, 10000.0)
        self.assertEqual(spec_for_backend(BY_KEY["zoom"], "V4L2"), BY_KEY["zoom"])

    def test_clamp_scale_value(self):
        spec = BY_KEY["wb_temperature"]
        self.assertEqual(clamp_scale_value(spec, 4632), 4650)
        self.assertEqual(clamp_scale_value(spec, 100), 2800)
        self.assertEqual(clamp_scale_value(spec, 9000), 6500)


class CameraToggleTests(unittest.TestCase):
    def test_auto_wb_and_autofocus_decode(self):
        self.assertTrue(decode_toggle("auto_wb", 1.0, "V4L2"))
        self.assertFalse(decode_toggle("auto_wb", 0.0, "V4L2"))
        self.assertTrue(decode_toggle("autofocus", 1.0, "DSHOW"))
        self.assertFalse(decode_toggle("autofocus", 0.0, "DSHOW"))
        self.assertEqual(toggle_candidates("auto_wb", False, "V4L2"), [0.0])

    def test_auto_exposure_semantics_dshow_and_v4l2(self):
        self.assertTrue(decode_toggle("auto_exposure", 0.75, "DSHOW"))
        self.assertFalse(decode_toggle("auto_exposure", 0.25, "DSHOW"))
        self.assertFalse(decode_toggle("auto_exposure", 0.0, "DSHOW"))
        self.assertTrue(decode_toggle("auto_exposure", 3.0, "V4L2"))
        self.assertFalse(decode_toggle("auto_exposure", 1.0, "V4L2"))
        self.assertEqual(toggle_candidates("auto_exposure", True, "DSHOW")[0], 0.75)
        self.assertEqual(toggle_candidates("auto_exposure", False, "DSHOW")[0], 0.25)
        self.assertEqual(toggle_candidates("auto_exposure", True, "V4L2")[0], 3.0)
        self.assertEqual(toggle_candidates("auto_exposure", False, "V4L2")[0], 1.0)
        self.assertTrue(decode_toggle("auto_exposure", 0.0, "MSMF"))


class CameraStreamControlsTests(unittest.TestCase):
    def setUp(self):
        FakeVideoCapture.instances.clear()
        self.patch_capture = mock.patch.object(
            camera_module.cv2, "VideoCapture", FakeVideoCapture
        )
        self.patch_backends = mock.patch.object(
            camera_module, "camera_backends", return_value=[cv2.CAP_DSHOW]
        )
        self.patch_capture.start()
        self.patch_backends.start()

    def tearDown(self):
        self.patch_backends.stop()
        self.patch_capture.stop()

    def _wait_live(self, stream, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snap = stream.snapshot()
            if snap.state == "live":
                return snap
            time.sleep(0.01)
        self.fail(f"Kamera testowa nie przeszła w stan live: {stream.snapshot()}")

    def test_controls_are_read_and_updated_through_worker(self):
        stream = camera_module.CameraStream(0)
        stream.start()
        try:
            snap = self._wait_live(stream)
            self.assertEqual(snap.backend_name, "DSHOW")
            self.assertEqual(set(snap.controls), {spec.key for spec in ALL_SPECS})
            self.assertEqual(snap.controls["zoom"].raw, 100.0)
            self.assertEqual(snap.controls["auto_exposure"].raw, 0.75)
            self.assertIsNone(snap.controls["zoom"].supported)

            self.assertTrue(stream.set_control("zoom", 180.0))
            snap = stream.snapshot()
            self.assertEqual(snap.controls["zoom"].raw, 180.0)
            self.assertTrue(snap.controls["zoom"].supported)

            self.assertTrue(stream.set_control("wb_temperature", 5200.0))
            self.assertEqual(stream.snapshot().controls["wb_temperature"].raw, 5200.0)

            # Parametr odrzucony przez kamerę -> wsparcie False
            capture = FakeVideoCapture.instances[-1]
            capture.unsupported.add(cv2.CAP_PROP_SHARPNESS)
            self.assertFalse(stream.set_control("sharpness", 55.0))
            snap = stream.snapshot()
            self.assertFalse(snap.controls["sharpness"].supported)

            # Odczyt ponownie zeruje znacznik wsparcia (pozwala spróbować jeszcze raz)
            self.assertTrue(stream.refresh_controls())
            self.assertIsNone(stream.snapshot().controls["sharpness"].supported)

            # Przełącznik auto ekspozycji (DSHOW: 0.75 auto, 0.25 manual)
            self.assertTrue(stream.set_toggle("auto_exposure", False))
            snap = stream.snapshot()
            self.assertEqual(snap.controls["auto_exposure"].raw, 0.25)
            self.assertTrue(snap.controls["auto_exposure"].supported)
            self.assertTrue(stream.set_toggle("auto_exposure", True))
            snap = stream.snapshot()
            self.assertEqual(snap.controls["auto_exposure"].raw, 0.75)

            self.assertTrue(stream.set_toggle("auto_wb", False))
            self.assertEqual(stream.snapshot().controls["auto_wb"].raw, 0.0)

            # Nieprawidłowe klucze
            self.assertFalse(stream.set_control("auto_wb", 1.0))
            self.assertFalse(stream.set_toggle("zoom", True))
            self.assertFalse(stream.set_control("nie-ma", 1.0))
        finally:
            stream.stop()
            self.assertFalse(stream.set_control("brightness", 10.0))
            self.assertFalse(stream.refresh_controls())
            self.assertTrue(FakeVideoCapture.instances[-1].released)

    def test_snapshot_defaults_keep_legacy_constructor_compatible(self):
        snap = camera_module.CameraSnapshot(None, 0, "stopped", "", 0.0, 0, 0)
        self.assertEqual(snap.controls, {})
        self.assertEqual(snap.backend_name, "")


if __name__ == "__main__":
    unittest.main()
