"""The extension module claims no static thread local storage.

glibc gives the libraries a process loads later a small block of static TLS, which
all of them share. An extension which claims a part of it (the flag `DF_STATIC_TLS`,
which one object compiled with the TLS model `initial-exec` sets for every thread
local of the module) can leave too little for the next one: `import torch` after this
package then fails with "cannot allocate memory in static TLS block".
"""

import struct
import sys
from pathlib import Path

import pkpdutils_core
import pytest

PT_DYNAMIC = 2
DT_FLAGS = 30
DF_STATIC_TLS = 0x10


def dynamic_flags(data: bytes) -> int:
    """`DT_FLAGS` of a little-endian ELF file of 64 bit."""
    assert data[:6] == b"\x7fELF\x02\x01"
    (offset,) = struct.unpack_from("<Q", data, 32)
    size, number = struct.unpack_from("<HH", data, 54)
    for k in range(number):
        kind, _, start, _, _, length = struct.unpack_from(
            "<IIQQQQ", data, offset + k * size
        )
        if kind == PT_DYNAMIC:
            for tag, value in struct.iter_unpack("<QQ", data[start : start + length]):
                if tag == DT_FLAGS:
                    return value
    return 0


@pytest.mark.skipif(sys.platform != "linux", reason="static TLS of glibc")
def test_the_extension_claims_no_static_tls() -> None:
    """The dynamic section of the installed module does not set `DF_STATIC_TLS`."""
    (extension,) = Path(pkpdutils_core.__file__).parent.glob("*.so")
    assert not dynamic_flags(extension.read_bytes()) & DF_STATIC_TLS
