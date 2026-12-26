import io
import math
import unittest
from collections import Counter

from PIL import Image

import imgcrypt

SEED = "una-semilla-de-prueba-123"


def make_image(fmt: str, size=(160, 120)) -> bytes:
    img = Image.new("RGB", size)
    px = img.load()
    for y in range(size[1]):
        for x in range(size[0]):
            px[x, y] = (x * 255 // size[0], y * 255 // size[1], (x + y) % 256)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def png_bytes_to_raw(png: bytes) -> bytes:
    return Image.open(io.BytesIO(png)).convert("RGB").tobytes()


def raw_to_png(raw: bytes, size) -> bytes:
    out = io.BytesIO()
    Image.frombytes("RGB", size, raw).save(out, format="PNG")
    return out.getvalue()


class CryptoTests(unittest.TestCase):
    def test_roundtrip_all_algorithms_and_formats(self):
        for alg in imgcrypt.ALGORITHMS:
            for fmt in ("PNG", "JPEG", "BMP", "GIF"):
                with self.subTest(alg=alg, fmt=fmt):
                    original = make_image(fmt)
                    encrypted = imgcrypt.encrypt_image(original, SEED, alg)
                    result = imgcrypt.decrypt_image(encrypted, SEED)
                    self.assertEqual(result.data, original)
                    self.assertEqual(result.format, fmt)

    def test_output_is_png_noise(self):
        original = make_image("BMP", (256, 256))  # BMP = sin compresión, muy estructurado
        encrypted = imgcrypt.encrypt_image(original, SEED)
        self.assertEqual(Image.open(io.BytesIO(encrypted)).format, "PNG")
        raw = png_bytes_to_raw(encrypted)
        counts = Counter(raw)
        entropy = -sum(c / len(raw) * math.log2(c / len(raw)) for c in counts.values())
        self.assertGreater(entropy, 7.99)
        self.assertAlmostEqual(sum(raw) / len(raw), 127.5, delta=2.0)

    def test_wrong_seed_fails(self):
        encrypted = imgcrypt.encrypt_image(make_image("PNG"), SEED)
        with self.assertRaises(imgcrypt.ImgCryptError):
            imgcrypt.decrypt_image(encrypted, "otra-semilla-distinta")

    def test_tampering_is_detected(self):
        encrypted = imgcrypt.encrypt_image(make_image("PNG"), SEED)
        img = Image.open(io.BytesIO(encrypted))
        raw = bytearray(img.convert("RGB").tobytes())
        raw[imgcrypt.HEADER_LEN + 10] ^= 0x01
        with self.assertRaises(imgcrypt.ImgCryptError):
            imgcrypt.decrypt_image(raw_to_png(bytes(raw), img.size), SEED)

    def test_tampering_header_is_detected(self):
        encrypted = imgcrypt.encrypt_image(make_image("PNG"), SEED)
        img = Image.open(io.BytesIO(encrypted))
        raw = bytearray(img.convert("RGB").tobytes())
        raw[6] ^= 0x01  # byte del salt
        with self.assertRaises(imgcrypt.ImgCryptError):
            imgcrypt.decrypt_image(raw_to_png(bytes(raw), img.size), SEED)

    def test_same_input_gives_different_output(self):
        original = make_image("PNG")
        a = imgcrypt.encrypt_image(original, SEED)
        b = imgcrypt.encrypt_image(original, SEED)
        self.assertNotEqual(png_bytes_to_raw(a), png_bytes_to_raw(b))

    def test_recompressed_as_jpeg_gives_clear_error(self):
        encrypted = imgcrypt.encrypt_image(make_image("PNG"), SEED)
        buf = io.BytesIO()
        Image.open(io.BytesIO(encrypted)).convert("RGB").save(buf, format="JPEG")
        with self.assertRaises(imgcrypt.ImgCryptError) as ctx:
            imgcrypt.decrypt_image(buf.getvalue(), SEED)
        self.assertIn("recomprimido", str(ctx.exception))

    def test_plain_image_is_rejected_on_decrypt(self):
        with self.assertRaises(imgcrypt.ImgCryptError):
            imgcrypt.decrypt_image(make_image("PNG"), SEED)

    def test_short_seed_and_bad_file_rejected(self):
        with self.assertRaises(imgcrypt.ImgCryptError):
            imgcrypt.encrypt_image(make_image("PNG"), "corta")
        with self.assertRaises(imgcrypt.ImgCryptError):
            imgcrypt.encrypt_image(b"esto no es una imagen", SEED)

    def test_generated_seed_is_valid_and_unique(self):
        a, b = imgcrypt.generate_seed(), imgcrypt.generate_seed()
        self.assertNotEqual(a, b)
        self.assertGreaterEqual(len(a), imgcrypt.MIN_SEED_CHARS)


if __name__ == "__main__":
    unittest.main()
