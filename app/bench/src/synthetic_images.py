"""Synthetic PNG images for image prompt profiles, written with the standard library alone because
the in-cluster Job runs a stock Python image with no imaging package. Each image is an 8-bit palette
PNG of seeded vertical bands and rectangles, so it is small enough to embed in a profile as a data
URI, and a vision encoder's cost depends only on its pixel dimensions, not on what it shows.

The PNGs are written stamp-ready: the zlib stream holds every scanline but the last as compressed
deflate data, then the last scanline as one stored, uncompressed block. stamp_uri() replaces that
row per request, so no two requests carry the same image and a server's image cache cannot serve a
repeat, at the cost of swapping a few hundred bytes and recomputing two checksums."""
import base64
import hashlib
import random
import struct
import zlib
from functools import lru_cache
from typing import NamedTuple

SIGNATURE = b"\x89PNG\r\n\x1a\n"
DATA_URI_PREFIX = "data:image/png;base64,"
PALETTE_COLORS = 64
BANDS = 16
RECTANGLES = 12
# CMF 0x78 (deflate, 32 KiB window) and FLG 0xDA (maximum compression), a valid zlib header pair.
ZLIB_HEADER = b"\x78\xda"
# BFINAL=1 with BTYPE=00: the last deflate block, stored without compression.
STORED_FINAL = b"\x01"


class StampBase(NamedTuple):
    """The parts of a stamp-ready PNG that every stamp of it reuses."""
    before_idat: bytes
    deflate_head: bytes
    prefix_adler: int
    after_idat: bytes
    width: int
    colors: int


def _chunk(kind: bytes, data: bytes) -> bytes:
    """One PNG chunk: length, type, data and the CRC over type and data."""
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _rows(rng: random.Random, width: int, height: int) -> list[bytearray]:
    """Palette indices for every row: seeded vertical bands, then seeded rectangles over them."""
    bands = [rng.randrange(PALETTE_COLORS) for _ in range(BANDS)]
    base = bytearray(bands[x * BANDS // width] for x in range(width))
    rows = [bytearray(base) for _ in range(height)]
    for _ in range(RECTANGLES):
        x0, y0 = rng.randrange(width), rng.randrange(height)
        x1 = min(width, x0 + rng.randrange(20, 200))
        y1 = min(height, y0 + rng.randrange(20, 160))
        fill = bytes([rng.randrange(PALETTE_COLORS)]) * (x1 - x0)
        for y in range(y0, y1):
            rows[y][x0:x1] = fill
    return rows


def _stamp_ready_idat(scanlines: list[bytes]) -> bytes:
    """The zlib stream: all scanlines but the last compressed, then the last as a stored block."""
    head = b"".join(scanlines[:-1])
    last = scanlines[-1]
    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)
    deflate = compressor.compress(head) + compressor.flush(zlib.Z_SYNC_FLUSH)
    stored = STORED_FINAL + struct.pack("<HH", len(last), len(last) ^ 0xFFFF) + last
    return ZLIB_HEADER + deflate + stored + struct.pack(">I", zlib.adler32(head + last))


def render_image(seed: str, width: int, height: int) -> bytes:
    """Render one stamp-ready palette PNG, byte-identical for the same seed and size."""
    rng = random.Random(seed)
    palette = bytes(rng.randrange(256) for _ in range(PALETTE_COLORS * 3))
    scanlines = [b"\x00" + bytes(row) for row in _rows(rng, width, height)]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0)
    return (SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"PLTE", palette)
            + _chunk(b"IDAT", _stamp_ready_idat(scanlines)) + _chunk(b"IEND", b""))


def data_uri(png: bytes) -> str:
    """Wrap PNG bytes as a base64 data URI."""
    return DATA_URI_PREFIX + base64.b64encode(png).decode("ascii")


def png_bytes(uri: str) -> bytes:
    """Decode a PNG data URI, raising ValueError for a wrong prefix, bad base64 or bad signature."""
    if not uri.startswith(DATA_URI_PREFIX):
        raise ValueError(f"not a {DATA_URI_PREFIX} URI: {uri[:40]!r}")
    try:
        png = base64.b64decode(uri[len(DATA_URI_PREFIX):], validate=True)
    except ValueError as exc:
        raise ValueError(f"image data URI is not valid base64: {exc}") from exc
    if not png.startswith(SIGNATURE):
        raise ValueError("image data URI does not hold a PNG signature")
    return png


def chunks(png: bytes) -> list[tuple[bytes, int, int]]:
    """Every chunk as (type, data start, data end), raising ValueError on a truncated chunk."""
    found = []
    at = len(SIGNATURE)
    while at < len(png):
        if at + 8 > len(png):
            raise ValueError("PNG chunk header is truncated")
        length, kind = struct.unpack(">I4s", png[at:at + 8])
        end = at + 8 + length
        if end + 4 > len(png):
            raise ValueError(f"PNG {kind!r} chunk is truncated")
        found.append((kind, at + 8, end))
        at = end + 4
    return found


def png_info(uri: str) -> tuple[int, int]:
    """Return (width, height) from a PNG data URI's IHDR, raising ValueError if it is not one."""
    png = png_bytes(uri)
    found = chunks(png)
    if not found or found[0][0] != b"IHDR" or found[0][2] - found[0][1] != 13:
        raise ValueError("PNG does not start with a 13-byte IHDR chunk")
    width, height = struct.unpack(">II", png[found[0][1]:found[0][1] + 8])
    if not width or not height:
        raise ValueError(f"PNG IHDR declares an empty image ({width}x{height})")
    return width, height


def idat_data(png: bytes) -> bytes:
    """The concatenated IDAT payload, which is the image's zlib stream."""
    return b"".join(png[start:end] for kind, start, end in chunks(png) if kind == b"IDAT")


def scanlines(data: bytes) -> bytes:
    """Decompress a zlib stream of scanlines, raising ValueError when it is corrupt."""
    try:
        return zlib.decompress(data)
    except zlib.error as exc:
        raise ValueError(f"PNG image data does not decompress: {exc}") from exc


def pixel_digest(uri: str) -> str:
    """sha256 of the decompressed scanlines, which identifies the pixels whatever the encoding."""
    return hashlib.sha256(scanlines(idat_data(png_bytes(uri)))).hexdigest()


@lru_cache(maxsize=256)
def stamp_base(uri: str) -> StampBase:
    """Split a stamp-ready PNG around its stored last row, raising ValueError if it has none."""
    png = png_bytes(uri)
    width, _ = png_info(uri)
    found = chunks(png)
    idats = [(start, end) for kind, start, end in found if kind == b"IDAT"]
    palettes = [(start, end) for kind, start, end in found if kind == b"PLTE"]
    if len(idats) != 1 or len(palettes) != 1:
        raise ValueError("a stamp-ready PNG has exactly one IDAT and one PLTE chunk")
    start, end = idats[0]
    data = png[start:end]
    row = 1 + width
    stored_at = len(data) - 4 - row - 5
    if stored_at < 2 or data[stored_at:stored_at + 5] != (
            STORED_FINAL + struct.pack("<HH", row, row ^ 0xFFFF)):
        raise ValueError("PNG is not stamp-ready: its last row is not a stored final block")
    return StampBase(before_idat=png[:start - 8], deflate_head=data[:stored_at + 5],
                     prefix_adler=zlib.adler32(scanlines(data)[:-row]), after_idat=png[end + 4:],
                     width=width, colors=(palettes[0][1] - palettes[0][0]) // 3)


def stamp_row(nonce: str, width: int, colors: int) -> bytes:
    """One scanline of palette indices derived from sha256(nonce), with its filter byte."""
    digest = hashlib.sha256(nonce.encode()).digest()
    repeated = digest * (width // len(digest) + 1)
    return b"\x00" + bytes(byte % colors for byte in repeated[:width])


def stamp_uri(uri: str, nonce: str) -> str:
    """Return the image with its last pixel row replaced by one derived from the nonce.

    The size, the dimensions and every other row are unchanged, so the server counts the
    same image tokens; only the image hash a cache would key on differs.
    """
    base = stamp_base(uri)
    row = stamp_row(nonce, base.width, base.colors)
    idat = base.deflate_head + row + struct.pack(">I", zlib.adler32(row, base.prefix_adler))
    return data_uri(base.before_idat + _chunk(b"IDAT", idat) + base.after_idat)
