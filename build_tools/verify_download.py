"""Build-time check of a downloaded release file: its size and its CRC-64 (the algorithm Aliyun OSS reports as
`x-oss-hash-crc64ecma`, CRC-64/XZ). The multipart ETag OSS returns for the big files is not an MD5, so size plus this
checksum, both read from the object's HEAD response on 2026-12-01, are the pin.

    python verify_download.py FILE EXPECTED_BYTES EXPECTED_CRC64
"""

import os
import sys

import crcmod


def main(path: str, size: str, crc: str) -> int:
    actual_size = os.path.getsize(path)
    fn = crcmod.mkCrcFun(0x142F0E1EBA9EA3693, initCrc=0, xorOut=0xFFFFFFFFFFFFFFFF, rev=True)
    value = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 24):
            value = fn(chunk, value)
    print(f"{path}: {actual_size} bytes, crc64 {value}")
    if actual_size != int(size) or value != int(crc):
        print(f"MISMATCH: expected {size} bytes and crc64 {crc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
