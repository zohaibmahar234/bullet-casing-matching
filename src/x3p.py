"""
Read NIST X3P files: a zip archive containing main.xml (metadata) and a
binary height-map payload. X3P is the standard format for 3D surface scans
in this field (ISO 25178-72).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

DTYPE_MAP = {"D": "<f8", "F": "<f4", "L": "<i4"}


def _find(node, name: str):
    return next(e for e in node.iter() if e.tag.endswith(name))


def read_x3p(path: Path | str) -> np.ndarray:
    """Returns a (ny, nx) float array of surface heights; NaN where no data."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("main.xml"))
        nx = int(_find(root, "SizeX").text)
        ny = int(_find(root, "SizeY").text)
        cz = _find(root, "CZ")
        dtype = DTYPE_MAP[_find(cz, "DataType").text]
        data_link = _find(root, "PointDataLink").text
        raw = z.read(data_link)
    arr = np.frombuffer(raw, dtype).astype(float).reshape(ny, nx)
    return arr


def make_synthetic_x3p(path: Path, size: int = 128, seed: int = 0,
                        signature: np.ndarray | None = None) -> None:
    """Write a fake X3P-shaped zip (same main.xml/PointData layout) so the
    reader and the rest of the pipeline can be tested without a real
    scanner file. `signature` lets two scans share the same underlying
    'gun' pattern, like two real casings fired from the same breech face.
    """
    rng = np.random.RandomState(seed)
    base = signature if signature is not None else rng.randn(size, size)
    heights = base + rng.randn(size, size) * 0.3
    xml_bytes = f"""<ISO5436_2>
  <Record1><Revision>x3p</Revision></Record1>
  <Record3>
    <MatrixDimension><SizeX>{size}</SizeX><SizeY>{size}</SizeY><SizeZ>1</SizeZ></MatrixDimension>
    <DataLink><PointDataLink>bindata/data.bin</PointDataLink>
      <CZ><DataType>D</DataType></CZ>
    </DataLink>
  </Record3>
</ISO5436_2>""".encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("main.xml", xml_bytes)
        z.writestr("bindata/data.bin", heights.astype("<f8").tobytes())
