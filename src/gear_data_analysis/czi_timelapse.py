"""Reader for uncompressed ZEN time-lapse CZI acquisitions.

Parses the ZISRAW segments directly (no third-party czi library): full-resolution
subblocks indexed by their C/T (and H/Z) coordinates, the XML metadata segment, and the
TimeStamps (CZTIMS) and EventList (CZEVL) attachments. Only uncompressed Gray8/Gray16
planes are accepted, which is what the LSM 900 wrote for these recordings.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

PIXEL_DTYPES = {0: np.uint8, 1: np.uint16}


class Czi:
    def __init__(self, path):
        self.path = Path(path)
        self._load(self.path.read_bytes())

    @classmethod
    def from_bytes(cls, data: bytes, filename: str):
        """Open an in-memory acquisition, for example a member of a ZIP archive."""
        acquisition = cls.__new__(cls)
        acquisition.path = Path(filename)
        acquisition._load(data)
        return acquisition

    def _load(self, data: bytes):
        self.data = data
        self.planes_index, self.attachments, self.xml = {}, {}, ""
        self._scan()

    def _scan(self):
        data, pos = self.data, 0
        while pos + 32 <= len(data):
            sid = data[pos:pos + 16].rstrip(b"\0").decode("latin-1")
            allocated, _ = struct.unpack_from("<qq", data, pos + 16)
            d = pos + 32
            if sid == "ZISRAWSUBBLOCK":
                meta_size, _, data_size = struct.unpack_from("<iiq", data, d)
                entry = d + 16
                if data[entry:entry + 2] != b"DV":
                    raise ValueError("Unexpected CZI directory entry")
                pixel_type, _, _, compression, pyramid = struct.unpack_from("<iqiiB", data, entry + 2)
                n_dims, = struct.unpack_from("<i", data, entry + 28)
                dims, p = {}, entry + 32
                for _ in range(n_dims):
                    name = data[p:p + 4].rstrip(b"\0").decode()
                    start, size, _, stored = struct.unpack_from("<iifi", data, p + 4)
                    dims[name] = (start, size, stored)
                    p += 20
                if pyramid == 0 and dims["X"][1] == dims["X"][2]:
                    if compression != 0 or pixel_type not in PIXEL_DTYPES:
                        raise ValueError("Only uncompressed Gray8/Gray16 CZI planes are supported")
                    meta_off = d + max(256, 48 + 20 * n_dims)
                    key = tuple(sorted((k, v[0]) for k, v in dims.items() if k not in ("X", "Y")))
                    self.planes_index[key] = (meta_off + meta_size, PIXEL_DTYPES[pixel_type], dims["Y"][2], dims["X"][2])
            elif sid == "ZISRAWMETADATA":
                xml_size, = struct.unpack_from("<i", data, d)
                self.xml = data[d + 256:d + 256 + xml_size].decode("utf-8", "replace")
            elif sid == "ZISRAWATTACH":
                data_size, = struct.unpack_from("<i", data, d)
                name = data[d + 16 + 48:d + 16 + 128].rstrip(b"\0").decode("latin-1")
                self.attachments[name] = data[d + 256:d + 256 + data_size]
            pos += 32 + allocated

    def plane(self, c: int, t: int) -> np.ndarray:
        """2-D plane of channel c, time point t (both 0-based); H and Z must be singleton."""
        hits = [v for k, v in self.planes_index.items() if dict(k).get("C", 0) == c and dict(k).get("T", 0) == t]
        if len(hits) != 1:
            raise ValueError(f"{self.path.name}: {len(hits)} planes for C={c} T={t}")
        offset, dtype, h, w = hits[0]
        return np.frombuffer(self.data, dtype, h * w, offset).reshape(h, w)

    @property
    def n_timepoints(self) -> int:
        return max(dict(k).get("T", 0) for k in self.planes_index) + 1

    @property
    def shape(self) -> tuple[int, int]:
        _, _, h, w = next(iter(self.planes_index.values()))
        return h, w

    def timestamps_s(self) -> np.ndarray:
        """Acquisition time of every time point, seconds from the experiment start."""
        raw = self.attachments["TimeStamps"]
        _, n = struct.unpack_from("<ii", raw, 0)
        return np.frombuffer(raw, "<f8", n, 8).copy()

    def events(self) -> list[tuple[float, int, str]]:
        """(time s, type, description); type 2 = start bleaching, 3 = end bleaching."""
        raw = self.attachments.get("EventList")
        if raw is None:
            return []
        _, n = struct.unpack_from("<ii", raw, 0)
        out, p = [], 8
        for _ in range(n):
            size, t, kind, dsize = struct.unpack_from("<idii", raw, p)
            out.append((t, kind, raw[p + 20:p + 20 + dsize].rstrip(b"\0").decode("latin-1")))
            p += size
        return out

    def pixel_size_um(self) -> tuple[float, float]:
        def scale(axis):
            m = re.search(rf'<Distance Id="{axis}">\s*<Value>([^<]+)</Value>', self.xml)
            return float(m.group(1)) * 1e6
        return scale("X"), scale("Y")

    def channel_names(self) -> list[str]:
        return list(dict.fromkeys(re.findall(r'<Channel Id="Channel:\d+" Name="([^"]+)"', self.xml)))

    def tag(self, name: str):
        m = re.search(rf"<{name}>([^<]*)</{name}>", self.xml)
        return m.group(1) if m else None

    def bleach_rectangle(self) -> dict:
        """The rectangular ZEN region flagged IsForBleach (µm, relative to the image centre; rotation in degrees)."""
        hits = re.findall(r'<RegionItem [^>]*RegionType="Rectangular" Width="([^"]+)" Height="([^"]+)" '
                          r'Rotation="([^"]+)" X="([^"]+)" Y="([^"]+)"[^>]*IsForBleach="true"', self.xml)
        if len(hits) != 1:
            raise ValueError(f"{self.path.name}: expected one rectangular bleach region, found {len(hits)}")
        w, h, rot, x, y = map(float, hits[0])
        if "<ImageCenterAsCoordinateReference>true</ImageCenterAsCoordinateReference>" not in self.xml:
            raise ValueError(f"{self.path.name}: bleach region is not referenced to the image centre")
        return {"width_um": w, "height_um": h, "rotation_deg": rot, "x_um": x, "y_um": y}
