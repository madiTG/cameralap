"""Testy generowania tonów WAV i backendów odtwarzania startera."""

from __future__ import annotations

import array
import io
import sys
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from cameralap.sound import TonePlayer, build_tone_wav


class ToneWavTests(unittest.TestCase):
    def test_build_tone_wav_is_valid_mono_pcm(self) -> None:
        data = build_tone_wav(700, 150)
        self.assertTrue(data.startswith(b"RIFF"))
        self.assertIn(b"WAVE", data[:16])

        with wave.open(io.BytesIO(data), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.getframerate(), 44100)
            self.assertEqual(wav.getnframes(), int(44100 * 0.15))
            frames = wav.readframes(wav.getnframes())

        samples = array.array("h")
        samples.frombytes(frames)
        if sys.byteorder != "little":
            samples.byteswap()
        # Początek i koniec mają obwiednię wyciszającą (brak trzasku).
        self.assertEqual(samples[0], 0)
        self.assertEqual(samples[-1], 0)
        # W środku ton ma wyraźną amplitudę.
        middle = samples[len(samples) // 2 - len(samples) // 8 : len(samples) // 2 + len(samples) // 8]
        self.assertGreater(max(abs(value) for value in middle), 5000)

    def test_start_tone_is_longer_than_countdown_tone(self) -> None:
        short = build_tone_wav(700, 150)
        long = build_tone_wav(1050, 450)
        self.assertGreater(len(long), len(short) * 2)

    def test_invalid_duration(self) -> None:
        with self.assertRaises(ValueError):
            build_tone_wav(700, 0)


class TonePlayerTests(unittest.TestCase):
    def test_no_backend_returns_false(self) -> None:
        with patch("cameralap.sound.sys.platform", "linux"), patch(
            "cameralap.sound.shutil.which", return_value=None
        ):
            player = TonePlayer()
            self.assertEqual(player._backend, "none")
            self.assertFalse(player.play(700, 150))
            player.close()

    def test_linux_process_backend_spawns_player_and_cleans_temp_files(self) -> None:
        created: list = []

        class FakePopen:
            def __init__(self, args, **kwargs):
                self.args = args
                self.kwargs = kwargs
                self.returncode = None
                created.append(self)

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -15

        def fake_which(name: str):
            return "/usr/bin/paplay" if name == "paplay" else None

        with patch("cameralap.sound.sys.platform", "linux"), patch(
            "cameralap.sound.shutil.which", side_effect=fake_which
        ), patch("cameralap.sound.subprocess.Popen", FakePopen):
            player = TonePlayer()
            self.assertEqual(player._backend, "process")
            self.assertEqual(player._command, ["paplay"])

            self.assertTrue(player.play(700, 150))
            self.assertEqual(len(created), 1)
            args = created[0].args
            self.assertEqual(args[0], "paplay")
            wav_path = Path(args[1])
            self.assertTrue(wav_path.exists())
            self.assertTrue(wav_path.read_bytes().startswith(b"RIFF"))
            tempdir = wav_path.parent
            self.assertTrue(tempdir.exists())

            # Kolejne odtworzenie tego samego tonu używa tego samego pliku.
            self.assertTrue(player.play(700, 150))
            self.assertEqual(created[1].args[1], args[1])

            player.close()
            self.assertEqual(created[0].returncode, -15)
            self.assertFalse(tempdir.exists())

    def test_windows_backend_uses_winsound_async(self) -> None:
        fake_winsound = types.ModuleType("winsound")
        fake_winsound.SND_FILENAME = 0x20000
        fake_winsound.SND_ASYNC = 0x0001
        fake_winsound.SND_NODEFAULT = 0x0002
        calls: list[tuple] = []

        def fake_play_sound(sound, flags):
            calls.append((sound, flags))

        fake_winsound.PlaySound = fake_play_sound

        with patch.dict(sys.modules, {"winsound": fake_winsound}), patch(
            "cameralap.sound.sys.platform", "win32"
        ):
            player = TonePlayer()
            self.assertEqual(player._backend, "winsound")
            self.assertTrue(player.play(1050, 450))

            self.assertEqual(len(calls), 1)
            path = Path(calls[0][0])
            flags = calls[0][1]
            self.assertTrue(path.exists())
            self.assertTrue(flags & fake_winsound.SND_FILENAME)
            self.assertTrue(flags & fake_winsound.SND_ASYNC)
            self.assertTrue(flags & fake_winsound.SND_NODEFAULT)

            player.close()
            self.assertEqual(calls[-1], (None, 0))
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
