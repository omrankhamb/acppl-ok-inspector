"""
Baumer Industrial Camera Driver (neoAPI / GenICam) for Jaguar Land Rover AOI.

Safely handles systems where Baumer neoAPI is not installed (falling back gracefully
so Upload / Webcam modes still work) and guards camera SDK calls with a thread lock.
"""

from __future__ import annotations

import importlib.util
import os
import struct
import threading
from typing import Optional

import numpy as np


def _configure_baumer_transport_layer() -> None:
    """Use Baumer's bundled GenTL producer without competing SDK producers."""
    if os.name != "nt":
        return

    spec = importlib.util.find_spec("neoapi")
    if spec is None or spec.origin is None:
        return

    baumer_sdk_dir = os.path.dirname(spec.origin)
    bitness = struct.calcsize("P") * 8
    path_variable = f"GENICAM_GENTL{bitness}_PATH"
    os.environ[path_variable] = baumer_sdk_dir


_configure_baumer_transport_layer()

try:
    import neoapi

    HAS_NEOAPI = True
except ImportError:
    neoapi = None
    HAS_NEOAPI = False


class BaumerCamera:
    """Thread-safe wrapper around Baumer neoAPI camera connection and BGR8 frame capture."""

    def __init__(self, serial_number: Optional[str] = None, auto_connect: bool = False):
        self.camera = None
        self.serial_number = serial_number
        self.last_error: str = ""
        self._lock = threading.Lock()
        if auto_connect:
            self.connect()

    def connect(self, serial_number: Optional[str] = None) -> bool:
        if serial_number is not None:
            self.serial_number = serial_number or None

        if not HAS_NEOAPI:
            self.last_error = "Baumer neoapi Python package is not installed on this PC."
            return False

        with self._lock:
            self._disconnect_unlocked()
            try:
                cam = neoapi.Cam()
                if self.serial_number:
                    cam.Connect(str(self.serial_number))
                else:
                    cam.Connect()

                # Keep the camera's natural/current exposure & gain unmodified (do not override ExposureTime).
                try:
                    if cam.f.PixelFormat.GetEnumValueList().IsReadable("BGR8"):
                        cam.f.PixelFormat.SetString("BGR8")
                except Exception:
                    pass

                self.camera = cam
                self.last_error = ""
                print(f"Baumer camera {self.serial_number or '(first available)'} connected")
                return True
            except Exception as e:
                self.camera = None
                try:
                    devices = neoapi.CamInfoList.Get()
                    devices.Refresh()
                    discovered = [
                        f"{d.GetSerialNumber()} ({d.GetModelName()}, connectable={d.IsConnectable()})"
                        for d in devices
                    ]
                except Exception as discovery_error:
                    discovered = [f"discovery failed: {discovery_error}"]

                self.last_error = (
                    f"Connection failed: {e}. Discovered: {discovered or 'no cameras'}. "
                    "Make sure Baumer Camera Explorer is closed."
                )
                print(f"Baumer camera {self.serial_number} {self.last_error}")
                return False

    def is_connected(self) -> bool:
        if self.camera is None:
            return False
        try:
            return bool(self.camera.IsConnected())
        except Exception:
            return False

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if not self.is_connected():
                return None
            try:
                img = self.camera.GetImage()
                if not img.IsEmpty():
                    arr = img.GetNPArray()
                    # Ensure contiguous 3-channel BGR uint8 array for OpenCV (preserving natural pixel values)
                    if arr is not None:
                        if arr.ndim == 2:
                            import cv2
                            return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR))
                        if arr.ndim == 3:
                            return np.ascontiguousarray(arr)
            except Exception as e:
                self.last_error = f"Frame capture error: {e}"
                print(f"Baumer frame capture error: {e}")
            return None

    def get_exposure(self) -> Optional[float]:
        with self._lock:
            if self.is_connected():
                try:
                    return float(self.camera.f.ExposureTime.Get())
                except Exception as e:
                    print(f"Failed to get exposure: {e}")
            return None

    def set_exposure(self, exposure_value: float) -> bool:
        with self._lock:
            if self.is_connected():
                try:
                    self.camera.f.ExposureTime.Set(float(exposure_value))
                    return True
                except Exception as e:
                    print(f"Failed to set exposure: {e}")
            return False

    def get_gain(self) -> Optional[float]:
        with self._lock:
            if self.is_connected():
                try:
                    return float(self.camera.f.Gain.Get())
                except Exception as e:
                    print(f"Failed to get gain: {e}")
            return None

    def set_gain(self, gain_value: float) -> bool:
        with self._lock:
            if self.is_connected():
                try:
                    self.camera.f.Gain.Set(float(gain_value))
                    return True
                except Exception as e:
                    print(f"Failed to set gain: {e}")
            return False

    def _disconnect_unlocked(self) -> None:
        if self.camera is not None:
            try:
                if self.camera.IsConnected():
                    self.camera.Disconnect()
                    print("Baumer camera disconnected")
            except Exception as e:
                print(f"Failed to disconnect camera: {e}")
            finally:
                self.camera = None

    def close(self) -> None:
        with self._lock:
            self._disconnect_unlocked()
