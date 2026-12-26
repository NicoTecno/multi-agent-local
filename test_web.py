import io
import re
import unittest

from PIL import Image

from app import app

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


class WebTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def _post(self, path, data, name, seed, **extra):
        form = {"file": (io.BytesIO(data), name), "seed": seed, **extra}
        return self.client.post(path, data=form, content_type="multipart/form-data")

    def test_index_loads(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_full_roundtrip_through_flask(self):
        original = make_image("JPEG")
        resp = self._post("/encrypt", original, "foto.jpg", SEED, algorithm="chacha20-poly1305")
        self.assertEqual(resp.status_code, 200)
        token = re.search(r"/download/([\w-]+)", resp.get_data(as_text=True)).group(1)
        encrypted = self.client.get(f"/download/{token}")
        self.assertEqual(encrypted.status_code, 200)
        self.assertIn("attachment", encrypted.headers["Content-Disposition"])

        resp = self._post("/decrypt", encrypted.data, "foto.cifrada.png", SEED)
        self.assertEqual(resp.status_code, 200)
        token = re.search(r"/download/([\w-]+)", resp.get_data(as_text=True)).group(1)
        decrypted = self.client.get(f"/download/{token}")
        self.assertEqual(decrypted.data, original)
        self.assertIn("foto.descifrada.jpg", decrypted.headers["Content-Disposition"])

    def test_wrong_seed_shows_error(self):
        resp = self._post("/encrypt", make_image("PNG"), "a.png", SEED)
        token = re.search(r"/download/([\w-]+)", resp.get_data(as_text=True)).group(1)
        encrypted = self.client.get(f"/download/{token}").data
        resp = self._post("/decrypt", encrypted, "a.cifrada.png", "semilla-incorrecta-99")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Semilla incorrecta", resp.get_data(as_text=True))

    def test_missing_file_and_unknown_token(self):
        resp = self.client.post("/encrypt", data={"seed": SEED})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(self.client.get("/download/no-existe").status_code, 404)


if __name__ == "__main__":
    unittest.main()
