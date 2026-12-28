import struct
import sys
import time
import types
import unittest
from unittest import mock

import cv2
import numpy as np

from cameralap import camera as camera_module
from cameralap import v4l2_controls as v4l2_module
from cameralap.camera_controls import (
    ALL_SPECS,
    BY_KEY,
    KIND_SCALE,
    KIND_TOGGLE,
    CameraControlState,
    backend_kind,
    camera_prop_id,
    clamp_scale_value,
    decode_toggle,
    exposure_range,
    format_control_value,
    spec_for_backend,
    toggle_candidates,
)
from cameralap.v4l2_controls import (
    V4L2_CIDS,
    VIDIOC_QUERYCTRL,
    V4L2ControlInfo,
    parse_format_reply,
    parse_parm_fps,
    parse_query_reply,
    query_device_controls,
)


class FakeVideoCapture:
    instances = []
    backend_name_class = "DSHOW"
    initial_unsupported: set[int] = set()

    def __init__(self, index, backend):
        self.index = index
        self.backend = backend
        self.backend_name = FakeVideoCapture.backend_name_class
        self.opened = True
        self.released = False
        self.unsupported = set(FakeVideoCapture.initial_unsupported)
        self.get_calls: list[int] = []
        self.set_calls: list[tuple[int, float]] = []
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
        if self.backend_name == "V4L2":
            self.props[cv2.CAP_PROP_EXPOSURE] = 156.0
            self.props[cv2.CAP_PROP_AUTO_EXPOSURE] = 3.0
        FakeVideoCapture.instances.append(self)

    def isOpened(self):
        return self.opened

    def getBackendName(self):
        return self.backend_name

    def set(self, prop, value):
        self.set_calls.append((prop, float(value)))
        if prop in self.unsupported:
            return False
        if prop == cv2.CAP_PROP_AUTO_EXPOSURE and float(value) not in (
            0.0,
            0.25,
            0.75,
            1.0,
            3.0,
        ):
            return False
        self.props[prop] = float(value)
        return True

    def get(self, prop):
        self.get_calls.append(prop)
        if prop in self.unsupported:
            return -1.0 if self.backend_name == "V4L2" else 0.0
        return self.props.get(prop, 0.0)

    def read(self):
        time.sleep(0.004)
        return True, np.full((48, 64, 3), 48, dtype=np.uint8)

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


class V4L2ControlQueryTests(unittest.TestCase):
    def test_cids_are_unique_and_match_v4l2_constants(self):
        self.assertEqual(len(V4L2_CIDS), len(set(V4L2_CIDS.values())))
        self.assertEqual(V4L2_CIDS["brightness"], 0x00980900)
        self.assertEqual(V4L2_CIDS["zoom"], 0x009A090D)
        self.assertEqual(V4L2_CIDS["wb_temperature"], 0x0098091A)
        self.assertEqual(VIDIOC_QUERYCTRL, 0xC0445624)

    def test_parse_query_reply_reads_ranges_and_flags(self):
        reply = struct.pack(
            "=II32siiiiIII",
            V4L2_CIDS["zoom"],
            1,
            b"Zoom, Absolute",
            100,
            500,
            1,
            100,
            0,
            0,
            0,
        )
        info = parse_query_reply(reply)
        self.assertIsNotNone(info)
        self.assertEqual((info.minimum, info.maximum, info.step, info.default), (100.0, 500.0, 1.0, 100.0))
        self.assertTrue(info.writable)

        disabled = struct.pack(
            "=II32siiiiIII",
            V4L2_CIDS["focus"],
            1,
            b"Focus",
            0,
            1023,
            1,
            0,
            v4l2_module.V4L2_CTRL_FLAG_DISABLED,
            0,
            0,
        )
        self.assertFalse(parse_query_reply(disabled).writable)
        self.assertIsNone(parse_query_reply(b"za-krotkie"))

    def test_query_device_controls_reads_supported_controls(self):
        calls = []

        def fake_ioctl(fd, request, buf, mutate=True):
            calls.append((fd, request))
            cid = struct.unpack_from("=I", buf, 0)[0]
            if cid == V4L2_CIDS["brightness"]:
                reply = struct.pack(
                    "=II32siiiiIII", cid, 1, b"Brightness", -64, 64, 1, 0, 0, 0, 0
                )
            elif cid == V4L2_CIDS["zoom"]:
                reply = struct.pack(
                    "=II32siiiiIII", cid, 1, b"Zoom", 100, 500, 1, 100, 0, 0, 0
                )
            else:
                raise OSError(22, "Invalid argument")
            buf[:] = reply
            return reply

        fake_fcntl = types.SimpleNamespace(ioctl=fake_ioctl)
        with mock.patch.object(v4l2_module.sys, "platform", "linux"), mock.patch.object(
            v4l2_module.os, "O_NONBLOCK", 0x800, create=True
        ), mock.patch.object(
            v4l2_module.os, "open", return_value=7
        ) as open_mock, mock.patch.object(v4l2_module.os, "close") as close_mock, mock.patch.dict(
            sys.modules, {"fcntl": fake_fcntl}
        ):
            controls = query_device_controls("/dev/video0")
        self.assertEqual(set(controls), {"brightness", "zoom"})
        self.assertEqual(controls["brightness"].minimum, -64.0)
        self.assertEqual(controls["brightness"].maximum, 64.0)
        self.assertEqual(controls["zoom"].minimum, 100.0)
        self.assertEqual(controls["zoom"].maximum, 500.0)
        self.assertEqual(open_mock.call_count, 1)
        close_mock.assert_called_once_with(7)
        self.assertTrue(calls)
        self.assertTrue(all(request == VIDIOC_QUERYCTRL for _, request in calls))

    def test_query_device_controls_returns_none_when_unavailable(self):
        with mock.patch.object(v4l2_module.sys, "platform", "win32"):
            self.assertIsNone(query_device_controls("/dev/video0"))
        with mock.patch.object(v4l2_module.sys, "platform", "linux"), mock.patch.object(
            v4l2_module.os, "open", side_effect=OSError(13, "Permission denied")
        ):
            self.assertIsNone(query_device_controls("/dev/video0"))


class CameraStreamControlsTests(unittest.TestCase):
    def setUp(self):
        FakeVideoCapture.instances.clear()
        FakeVideoCapture.backend_name_class = "DSHOW"
        FakeVideoCapture.initial_unsupported = set()
        self.patch_capture = mock.patch.object(
            camera_module.cv2, "VideoCapture", FakeVideoCapture
        )
        self.patch_backends = mock.patch.object(
            camera_module, "camera_backends", return_value=[cv2.CAP_DSHOW]
        )
        self.patch_query = mock.patch.object(
            camera_module, "query_v4l2_controls", return_value=None
        )
        self.patch_capture.start()
        self.patch_backends.start()
        self.patch_query.start()

    def tearDown(self):
        self.patch_query.stop()
        self.patch_backends.stop()
        self.patch_capture.stop()
        FakeVideoCapture.backend_name_class = "DSHOW"
        FakeVideoCapture.initial_unsupported = set()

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

    def test_v4l2_uses_device_ranges_and_skips_unsupported_controls(self):
        ranges = {
            "zoom": V4L2ControlInfo(100.0, 500.0, 1.0, 100.0),
            "exposure": V4L2ControlInfo(1.0, 5000.0, 1.0, 156.0),
            "gain": V4L2ControlInfo(0.0, 255.0, 1.0, 0.0),
            "brightness": V4L2ControlInfo(-64.0, 64.0, 1.0, 0.0),
            "contrast": V4L2ControlInfo(0.0, 255.0, 1.0, 128.0),
            "auto_exposure": V4L2ControlInfo(0.0, 3.0, 1.0, 3.0),
        }
        FakeVideoCapture.backend_name_class = "V4L2"
        allowed_props = {
            camera_prop_id(BY_KEY[key])
            for key in ranges
            if camera_prop_id(BY_KEY[key]) is not None
        }
        allowed_props.add(cv2.CAP_PROP_FOURCC)
        allowed_props.add(cv2.CAP_PROP_FPS)
        with mock.patch.object(
            camera_module, "camera_backends", return_value=[cv2.CAP_V4L2]
        ), mock.patch.object(
            camera_module, "query_v4l2_controls", return_value=ranges
        ):
            stream = camera_module.CameraStream(0)
            stream.start()
            try:
                snap = self._wait_live(stream)
                capture = FakeVideoCapture.instances[-1]
                self.assertEqual(snap.backend_name, "V4L2")
                self.assertEqual(snap.controls["zoom"].raw, 100.0)
                self.assertEqual(snap.controls["zoom"].minimum, 100.0)
                self.assertEqual(snap.controls["zoom"].maximum, 500.0)
                self.assertEqual(snap.controls["zoom"].step, 1.0)
                self.assertIsNone(snap.controls["zoom"].supported)
                self.assertFalse(snap.controls["wb_temperature"].supported)
                self.assertIsNone(snap.controls["wb_temperature"].raw)
                # Odczyt początkowy nie pyta sterownika o nieobsługiwane kontrolki
                self.assertTrue(set(capture.get_calls) <= allowed_props)
                self.assertNotIn(cv2.CAP_PROP_WB_TEMPERATURE, capture.get_calls)

                # Zmiana zoomu: tylko set/get zoomu, bez pełnego odczytu wszystkich opcji
                capture.set_calls.clear()
                capture.get_calls.clear()
                self.assertTrue(stream.set_control("zoom", 250.0))
                self.assertEqual(capture.set_calls, [(cv2.CAP_PROP_ZOOM, 250.0)])
                self.assertEqual(capture.get_calls, [cv2.CAP_PROP_ZOOM])
                self.assertEqual(stream.snapshot().controls["zoom"].raw, 250.0)

                # Wartość poza zakresem V4L2 jest przycinana przed wysłaniem
                capture.set_calls.clear()
                self.assertTrue(stream.set_control("zoom", 9999.0))
                self.assertEqual(capture.set_calls, [(cv2.CAP_PROP_ZOOM, 500.0)])
                self.assertEqual(stream.snapshot().controls["zoom"].raw, 500.0)

                # Nieobsługiwany parametr: zero wywołań set/get do sterownika
                capture.set_calls.clear()
                capture.get_calls.clear()
                self.assertFalse(stream.set_control("wb_temperature", 4600.0))
                self.assertEqual(capture.set_calls, [])
                self.assertEqual(capture.get_calls, [])

                # Auto ekspozycja V4L2: 1.0 = manual, 3.0 = auto; odczyt tylko powiązanych
                capture.set_calls.clear()
                capture.get_calls.clear()
                self.assertTrue(stream.set_toggle("auto_exposure", False))
                snap = stream.snapshot()
                self.assertEqual(snap.controls["auto_exposure"].raw, 1.0)
                self.assertTrue(snap.controls["auto_exposure"].supported)
                self.assertIn(cv2.CAP_PROP_AUTO_EXPOSURE, capture.get_calls)
                self.assertIn(cv2.CAP_PROP_EXPOSURE, capture.get_calls)
                self.assertNotIn(cv2.CAP_PROP_WB_TEMPERATURE, capture.get_calls)
                self.assertLessEqual(len(capture.get_calls), 3)
                # W90 na V4L2 potrzebuje jawnego zapisu ekspozycji po
                # wyłączeniu autoekspozycji, inaczej zostaje na 15 FPS.
                self.assertIn(
                    (cv2.CAP_PROP_EXPOSURE, 156.0),
                    capture.set_calls,
                )

                # Odczyt z przycisku również pomija nieobsługiwane kontrolki
                capture.get_calls.clear()
                self.assertTrue(stream.refresh_controls())
                self.assertTrue(set(capture.get_calls) <= allowed_props)
            finally:
                stream.stop()

    def test_v4l2_negative_readback_marks_control_unsupported_without_query(self):
        FakeVideoCapture.backend_name_class = "V4L2"
        FakeVideoCapture.initial_unsupported = {
            cv2.CAP_PROP_ZOOM,
            cv2.CAP_PROP_WB_TEMPERATURE,
        }
        with mock.patch.object(
            camera_module, "camera_backends", return_value=[cv2.CAP_V4L2]
        ):
            stream = camera_module.CameraStream(0)
            stream.start()
            try:
                snap = self._wait_live(stream)
                capture = FakeVideoCapture.instances[-1]
                self.assertFalse(snap.controls["zoom"].supported)
                self.assertIsNone(snap.controls["zoom"].raw)
                self.assertFalse(snap.controls["wb_temperature"].supported)
                capture.set_calls.clear()
                capture.get_calls.clear()
                self.assertFalse(stream.set_control("zoom", 200.0))
                self.assertEqual(capture.set_calls, [])
                self.assertEqual(capture.get_calls, [])
            finally:
                stream.stop()

    def test_high_fps_requests_mjpg_and_sets_requested_fps(self):
        stream = camera_module.CameraStream(0, fps=60.0)
        stream.start()
        try:
            self._wait_live(stream)
            capture = FakeVideoCapture.instances[-1]
            mjpg = float(cv2.VideoWriter_fourcc(*"MJPG"))
            self.assertIn((cv2.CAP_PROP_FOURCC, mjpg), capture.set_calls)
            self.assertIn((cv2.CAP_PROP_FPS, 60.0), capture.set_calls)
        finally:
            stream.stop()

        stream30 = camera_module.CameraStream(0, fps=30.0)
        stream30.start()
        try:
            self._wait_live(stream30)
            capture30 = FakeVideoCapture.instances[-1]
            self.assertNotIn(
                cv2.CAP_PROP_FOURCC, [prop for prop, _ in capture30.set_calls]
            )
            self.assertIn((cv2.CAP_PROP_FPS, 30.0), capture30.set_calls)
        finally:
            stream30.stop()

    def test_v4l2_30fps_requests_mjpg(self):
        FakeVideoCapture.backend_name_class = "V4L2"
        with mock.patch.object(camera_module.cv2, "VideoCapture", FakeVideoCapture):
            stream = camera_module.CameraStream(0, fps=30.0)
            stream.start()
            try:
                self._wait_live(stream)
                capture = FakeVideoCapture.instances[-1]
                mjpg = float(cv2.VideoWriter_fourcc(*"MJPG"))
                self.assertIn((cv2.CAP_PROP_FOURCC, mjpg), capture.set_calls)
                self.assertIn((cv2.CAP_PROP_FPS, 30.0), capture.set_calls)
            finally:
                stream.stop()

    def test_v4l2_reapplies_mjpg_after_resolution(self):
        FakeVideoCapture.backend_name_class = "V4L2"
        with mock.patch.object(camera_module.cv2, "VideoCapture", FakeVideoCapture):
            stream = camera_module.CameraStream(0, fps=30.0)
            stream.start()
            try:
                self._wait_live(stream)
                capture = FakeVideoCapture.instances[-1]
                mjpg = float(cv2.VideoWriter_fourcc(*"MJPG"))
                calls = capture.set_calls
                fourcc_idx = max(
                    i
                    for i, (prop, value) in enumerate(calls)
                    if prop == cv2.CAP_PROP_FOURCC and value == mjpg
                )
                width_idx = max(
                    i for i, (prop, _v) in enumerate(calls)
                    if prop == cv2.CAP_PROP_FRAME_WIDTH
                )
                height_idx = max(
                    i for i, (prop, _v) in enumerate(calls)
                    if prop == cv2.CAP_PROP_FRAME_HEIGHT
                )
                fps_idx = max(
                    i for i, (prop, _v) in enumerate(calls)
                    if prop == cv2.CAP_PROP_FPS
                )
                self.assertGreater(fourcc_idx, width_idx)
                self.assertGreater(fourcc_idx, height_idx)
                self.assertGreater(fps_idx, fourcc_idx)
            finally:
                stream.stop()

    def test_msmf_passes_format_in_constructor_params(self):
        with mock.patch.object(
            camera_module.cv2, "VideoCapture", return_value=mock.Mock()
        ) as ctor:
            stream = camera_module.CameraStream(0, fps=30.0)
            stream._open_capture(cv2.CAP_MSMF)
            self.assertEqual(
                ctor.call_args,
                mock.call(
                    0,
                    cv2.CAP_MSMF,
                    [cv2.CAP_PROP_FRAME_WIDTH, 1280],
                ),
            )
            stream90 = camera_module.CameraStream(0, fps=90.0)
            stream90._open_capture(cv2.CAP_MSMF)
            self.assertEqual(
                ctor.call_args,
                mock.call(
                    0,
                    cv2.CAP_MSMF,
                    [cv2.CAP_PROP_FRAME_WIDTH, 1280, cv2.CAP_PROP_FPS, 90],
                ),
            )

    def test_msmf_configure_does_not_touch_properties(self):
        capture = mock.Mock()
        stream = camera_module.CameraStream(0, fps=30.0)
        stream._configure_capture(capture, "MSMF")
        capture.set.assert_not_called()
        capture.get.assert_not_called()

    def test_dshow_low_fps_falls_back_to_msmf(self):
        class SlowBackendCapture(FakeVideoCapture):
            def __init__(self, index, backend):
                super().__init__(index, backend)
                self.backend_name = "DSHOW" if backend == cv2.CAP_DSHOW else "MSMF"
                self.slow = backend == cv2.CAP_DSHOW

            def read(self):
                time.sleep(0.07 if self.slow else 0.004)
                return True, np.full((48, 64, 3), 48, dtype=np.uint8)

        with (
            mock.patch.object(camera_module.cv2, "VideoCapture", SlowBackendCapture),
            mock.patch.object(
                camera_module,
                "camera_backends",
                return_value=[cv2.CAP_DSHOW, cv2.CAP_MSMF],
            ),
        ):
            stream = camera_module.CameraStream(0, fps=30.0)
            stream.start()
            try:
                snap = self._wait_live(stream)
                self.assertEqual(snap.backend_name, "MSMF")
                self.assertEqual(len(FakeVideoCapture.instances), 2)
                self.assertTrue(FakeVideoCapture.instances[0].released)
            finally:
                stream.stop()

    def test_dshow_black_frames_fall_back_to_msmf(self):
        class BackendCapture(FakeVideoCapture):
            def __init__(self, index, backend):
                super().__init__(index, backend)
                self.backend_name = "DSHOW" if backend == cv2.CAP_DSHOW else "MSMF"
                self.blank = backend == cv2.CAP_DSHOW

            def read(self):
                time.sleep(0.004)
                if self.blank:
                    return True, np.zeros((48, 64, 3), dtype=np.uint8)
                return True, np.full((48, 64, 3), 48, dtype=np.uint8)

        with (
            mock.patch.object(camera_module.cv2, "VideoCapture", BackendCapture),
            mock.patch.object(
                camera_module,
                "camera_backends",
                return_value=[cv2.CAP_DSHOW, cv2.CAP_MSMF],
            ),
        ):
            stream = camera_module.CameraStream(0, fps=30.0)
            stream.start()
            try:
                snap = self._wait_live(stream)
                self.assertEqual(snap.backend_name, "MSMF")
                self.assertEqual(len(FakeVideoCapture.instances), 2)
                self.assertTrue(FakeVideoCapture.instances[0].released)
                self.assertFalse(FakeVideoCapture.instances[1].released)
            finally:
                stream.stop()

    def test_new_stream_waits_for_previous_msmf_open(self):
        class SlowOpenCapture(FakeVideoCapture):
            def __init__(self, index, backend):
                time.sleep(0.15)
                super().__init__(index, backend)
                self.backend_name = "MSMF"

            def read(self):
                time.sleep(0.004)
                return True, np.full((48, 64, 3), 48, dtype=np.uint8)

        with (
            mock.patch.object(camera_module.cv2, "VideoCapture", SlowOpenCapture),
            mock.patch.object(
                camera_module,
                "camera_backends",
                return_value=[cv2.CAP_MSMF],
            ),
        ):
            first = camera_module.CameraStream(0, fps=30.0)
            first.start()
            time.sleep(0.03)
            first.stop(timeout=0.01)  # przerwanie w trakcie wolnego otwierania
            second = camera_module.CameraStream(0, fps=30.0)
            second.start()
            try:
                snap = self._wait_live(second)
                self.assertEqual(snap.backend_name, "MSMF")
                self.assertEqual(len(FakeVideoCapture.instances), 2)
                self.assertTrue(FakeVideoCapture.instances[0].released)
                self.assertFalse(FakeVideoCapture.instances[1].released)
            finally:
                second.stop()
                first.stop(timeout=1.0)

    def test_snapshot_defaults_keep_legacy_constructor_compatible(self):
        snap = camera_module.CameraSnapshot(None, 0, "stopped", "", 0.0, 0, 0)
        self.assertEqual(snap.controls, {})
        self.assertEqual(snap.backend_name, "")

    def test_quiet_opencv_logs_restores_log_level(self):
        logging = camera_module._cv_logging
        if logging is None:
            self.skipTest("Brak cv2.utils.logging w tej wersji OpenCV")
        before = logging.getLogLevel()
        with camera_module._quiet_opencv_logs():
            self.assertEqual(logging.getLogLevel(), logging.LOG_LEVEL_SILENT)
        self.assertEqual(logging.getLogLevel(), before)


class V4L2FormatParsingTests(unittest.TestCase):
    def test_parse_format_reply(self):
        offset = v4l2_module._FORMAT_PAYLOAD_OFFSET
        data = bytearray(208)
        struct.pack_into("=I", data, 0, 1)
        pixelformat = int.from_bytes(b"MJPG", "little")
        struct.pack_into(
            "=IIIIIII", data, offset, 1280, 720, pixelformat, 1, 0, 1843200, 8
        )
        self.assertEqual(
            parse_format_reply(bytes(data)),
            (1280, 720, "MJPG", 0, 1843200),
        )

    def test_parse_parm_fps(self):
        data = bytearray(204)
        struct.pack_into("=IIIII", data, 0, 1, 0, 0, 1, 30)
        self.assertAlmostEqual(parse_parm_fps(bytes(data)), 30.0)
        struct.pack_into("=IIIII", data, 0, 1, 0, 0, 1, 0)
        self.assertEqual(parse_parm_fps(bytes(data)), 0.0)
        self.assertEqual(parse_parm_fps(b""), 0.0)

    def test_parse_mode_enumeration_replies(self):
        pix = int.from_bytes(b"MJPG", "little")
        fmtdesc = bytearray(64)
        struct.pack_into("=I", fmtdesc, 44, pix)
        self.assertEqual(v4l2_module.parse_fmtdesc_reply(bytes(fmtdesc)), ("MJPG", pix))

        framesize = bytearray(44)
        struct.pack_into("=III", framesize, 8, 1, 1920, 1080)
        self.assertEqual(
            v4l2_module.parse_framesize_reply(bytes(framesize)),
            (1, 1920, 1080),
        )
        struct.pack_into("=III", framesize, 8, 2, 0, 0)
        self.assertIsNone(v4l2_module.parse_framesize_reply(bytes(framesize)))

        frmival = bytearray(52)
        struct.pack_into("=III", frmival, 16, 1, 1, 30)
        self.assertEqual(
            v4l2_module.parse_frameinterval_reply(bytes(frmival)),
            (1, 1, 30),
        )
        struct.pack_into("=III", frmival, 16, 1, 1, 0)
        self.assertEqual(
            v4l2_module.parse_frameinterval_reply(bytes(frmival)),
            (1, 1, 0),
        )

    def test_enumerate_device_modes_reads_formats_sizes_and_fps(self):
        mjpg = int.from_bytes(b"MJPG", "little")
        yuyv = int.from_bytes(b"YUYV", "little")

        def fake_ioctl(fd, request, buf, mutate=True):
            if request == v4l2_module.VIDIOC_ENUM_FMT:
                index = struct.unpack_from("=I", buf, 0)[0]
                formats = [mjpg, yuyv]
                if index >= len(formats):
                    raise OSError(22, "Invalid argument")
                reply = bytearray(64)
                struct.pack_into("=II", reply, 0, index, 1)
                struct.pack_into("=I", reply, 44, formats[index])
                buf[:] = reply
                return bytes(buf)
            if request == v4l2_module.VIDIOC_ENUM_FRAMESIZES:
                index, pixfmt = struct.unpack_from("=II", buf, 0)
                sizes = {
                    mjpg: [(1280, 720), (1920, 1080)],
                    yuyv: [(1280, 720)],
                }.get(pixfmt, [])
                if index >= len(sizes):
                    raise OSError(22, "Invalid argument")
                width, height = sizes[index]
                reply = bytearray(44)
                struct.pack_into("=II", reply, 0, index, pixfmt)
                struct.pack_into("=III", reply, 8, 1, width, height)
                buf[:] = reply
                return bytes(buf)
            if request == v4l2_module.VIDIOC_ENUM_FRAMEINTERVALS:
                index, pixfmt, width, height = struct.unpack_from("=IIII", buf, 0)
                fps_map = {
                    (mjpg, 1280, 720): [30],
                    (mjpg, 1920, 1080): [30],
                    (yuyv, 1280, 720): [15],
                }
                fps_values = fps_map.get((pixfmt, width, height), [])
                if index >= len(fps_values):
                    raise OSError(22, "Invalid argument")
                reply = bytearray(52)
                struct.pack_into("=IIII", reply, 0, index, pixfmt, width, height)
                struct.pack_into("=III", reply, 16, 1, 1, fps_values[index])
                buf[:] = reply
                return bytes(buf)
            raise OSError(25, "Inappropriate ioctl")

        fake_fcntl = types.SimpleNamespace(ioctl=fake_ioctl)
        with mock.patch.object(v4l2_module.sys, "platform", "linux"), mock.patch.object(
            v4l2_module.os, "O_NONBLOCK", 0x800, create=True
        ), mock.patch.object(v4l2_module.os, "open", return_value=7), mock.patch.object(
            v4l2_module.os, "close"
        ), mock.patch.dict(sys.modules, {"fcntl": fake_fcntl}):
            modes = v4l2_module.enumerate_device_modes("/dev/video0")
        self.assertEqual(
            [(m.pixel_format, m.width, m.height, m.fps) for m in modes],
            [
                ("MJPG", 1280, 720, (30.0,)),
                ("MJPG", 1920, 1080, (30.0,)),
                ("YUYV", 1280, 720, (15.0,)),
            ],
        )


class StreamDiagnosticsTests(unittest.TestCase):
    def test_decode_fourcc(self):
        self.assertEqual(camera_module.decode_fourcc(cv2.VideoWriter_fourcc(*"MJPG")), "MJPG")
        self.assertEqual(camera_module.decode_fourcc(cv2.VideoWriter_fourcc(*"YUYV")), "YUYV")
        self.assertEqual(camera_module.decode_fourcc(22), "")
        self.assertEqual(camera_module.decode_fourcc(None), "")

    def test_diagnostics_shows_uncompressed_bandwidth(self):
        snap = camera_module.CameraSnapshot(
            None,
            1,
            "live",
            "",
            15.0,
            1280,
            720,
            fourcc="YUYV",
            backend_name="V4L2",
            negotiated_fps=30.0,
        )
        text = camera_module.format_stream_diagnostics(snap, 30.0)
        self.assertIn("1280x720", text)
        self.assertIn("format: YUYV", text)
        self.assertIn("backend: V4L2", text)
        self.assertIn("FPS: 15.0", text)
        self.assertIn("~221 Mb/s", text)
        self.assertIn("442 Mb/s", text)

    def test_diagnostics_shows_compressed_format(self):
        snap = camera_module.CameraSnapshot(
            None,
            1,
            "live",
            "",
            30.0,
            1280,
            720,
            fourcc="MJPG",
            backend_name="V4L2",
            negotiated_fps=30.0,
        )
        text = camera_module.format_stream_diagnostics(snap, 30.0)
        self.assertIn("format: MJPG", text)
        self.assertIn("strumień: kompresowany", text)
        self.assertNotIn("Mb/s", text)

    def test_diagnostics_warns_about_auto_exposure_on_low_fps_v4l2(self):
        snap = camera_module.CameraSnapshot(
            None,
            1,
            "live",
            "",
            15.0,
            1280,
            720,
            controls={
                "auto_exposure": CameraControlState("auto_exposure", 3.0, True)
            },
            fourcc="MJPG",
            backend_name="V4L2",
            negotiated_fps=30.0,
        )
        text = camera_module.format_stream_diagnostics(snap, 30.0)
        self.assertIn("autoekspozycji", text)
        self.assertIn("wyłącz Auto ekspozycję", text)

    def test_diagnostics_connecting(self):
        snap = camera_module.CameraSnapshot(
            None, 0, "connecting", "", 0.0, 0, 0, backend_name="MSMF"
        )
        self.assertEqual(
            camera_module.format_stream_diagnostics(snap, 30.0),
            "Diagnostyka: łączenie (MSMF)...",
        )


if __name__ == "__main__":
    unittest.main()
