"""
main_v3.py - CrewAI + LM Studio, con el control del proceso en PYTHON y no en el LLM.

Qué aprendimos del log de la v2 (el modelo escribía todo bien a medias y se quedaba sin
iteraciones):
  - Gastaba iteraciones releyendo el archivo de tests 3 veces y reescribiendo los 4
    archivos enteros en cada ronda; corrió los tests solo 2 veces en ~30 iteraciones.
  - Sus errores eran chicos (os.ceil en vez de math.ceil, un largo mal calculado), pero
    cada corrección le costaba reescribir todo.
  - Los tracebacks de pytest incluían código fuente de Pillow/Flask: miles de tokens inútiles.

Qué cambia acá:
  1. ETAPAS: primero solo imgcrypt.py (test_core.py), después solo la web (test_web.py).
  2. Los TESTS corren desde este script (no los decide el agente). Si fallan, el script
     arranca un intento NUEVO, con contexto limpio, y le pasa al agente: la spec, los tests,
     los archivos actuales y el error. Nada de releer archivos ni de contexto acumulado.
  3. Salida de tests corta (unittest -f: se frena en el primer fallo, sin código de librerías).
  4. replace_in_file: corregir un fragmento en vez de reescribir el archivo completo.
  5. Los tests se RESTAURAN antes de cada corrida: el agente no puede "arreglarlos".
  6. requirements.txt y pip install los hace el script: son tareas sin valor para el LLM.
  7. Todo queda en run_log.txt (un solo archivo para revisarlo).

Uso (carpeta del proyecto, venv activado):
    pip install -U crewai crewai-tools
    python main_v3.py
Archivos necesarios al lado de este script: test_core.py y test_web.py.
Resultado en ./output/
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from crewai_tools import FileWriterTool

ROOT = Path(__file__).resolve().parent
PROJECT_DIR = ROOT / "output"
LOG_DIR = ROOT / "logs"
RUN_LOG = ROOT / "run_log.txt"

# Poné el "Context Length" con el que CARGASTE el modelo en LM Studio.
CONTEXT_TOKENS = 16384
MAX_ATTEMPTS = 5      # intentos por etapa (cada uno arranca con contexto limpio)
MAX_ITER = 15         # iteraciones del agente dentro de un intento
TEST_FILES = ("test_core.py", "test_web.py")
REQUIREMENTS = "Flask>=3.0,<4\nPillow>=10.4\ncryptography>=43\n"

llm = LLM(
    model="openai/qwen_qwen3.6-35b-a3b",
    base_url="http://localhost:1234/v1",
    api_key="not-needed",
    temperature=0.1,
    context_window_size=CONTEXT_TOKENS,
)


# --- Utilidades --------------------------------------------------------------
def log(text: str = "") -> None:
    print(text, flush=True)
    with RUN_LOG.open("a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def restore_tests() -> None:
    for name in TEST_FILES:
        shutil.copy(ROOT / name, PROJECT_DIR / name)


def run_tests(test_file: str) -> tuple[bool, str]:
    """Corre un archivo de tests con unittest (se frena en el primer fallo)."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    module = test_file[:-3]
    try:
        done = subprocess.run(
            [sys.executable, "-m", "unittest", "-f", module],
            cwd=PROJECT_DIR, capture_output=True, text=True, timeout=300, env=env,
        )
    except subprocess.TimeoutExpired:
        return False, "Timeout (300 s) corriendo los tests."
    return done.returncode == 0, (done.stdout + done.stderr)[-3500:]


def prepare_workspace() -> None:
    PROJECT_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    for name in TEST_FILES:
        if not (ROOT / name).exists():
            sys.exit(f"Falta {name} al lado de main_v3.py.")
    (PROJECT_DIR / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    restore_tests()
    log("Instalando dependencias...")
    done = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
        cwd=PROJECT_DIR, capture_output=True, text=True,
    )
    if done.returncode != 0:
        sys.exit("pip install falló:\n" + (done.stdout + done.stderr)[-1500:])


# --- Herramientas del agente ---------------------------------------------------
write_file = FileWriterTool(base_dir=str(PROJECT_DIR))

_ALLOWED = {"python", "pip", "pytest"}
_CD_PREFIX = re.compile(r'^\s*cd\s+(?:/d\s+)?(?:"[^"]*"|\S+)\s*(?:&&|;)\s*', re.IGNORECASE)
_HELP = (
    "Ya estás DENTRO de la carpeta del proyecto: no uses cd ni encadenes comandos con && o |. "
    "Un solo comando por llamada. Por ejemplo:\n"
    "  python -m unittest -f test_core\n"
    '  python -c "import imgcrypt"'
)


def _prepare_command(command: str):
    """Devuelve (argumentos, None) o (None, mensaje_de_error_accionable)."""
    command = _CD_PREFIX.sub("", command.strip(), count=1)
    if "&&" in command or "||" in command:
        return None, "Comando rechazado: no se puede encadenar comandos. " + _HELP
    try:
        parts = shlex.split(command.replace("\\", "\\\\"), posix=True)
    except ValueError as exc:
        return None, f"Comando inválido ({exc}). " + _HELP
    if not parts:
        return None, "Comando vacío. " + _HELP
    if parts[0] not in _ALLOWED:
        return None, f"Comando rechazado: '{parts[0]}' no está permitido. " + _HELP
    if parts[0] == "python":
        parts[0] = sys.executable
    elif parts[0] == "pip":
        parts = [sys.executable, "-m", "pip", *parts[1:]]
    else:
        parts = [sys.executable, "-m", "pytest", *parts[1:]]
    return parts, None


@tool("run_command")
def run_command(command: str) -> str:
    """Ejecuta UN comando dentro de la carpeta del proyecto y devuelve su salida.
    No uses cd ni &&. Solo python, pip y pytest. Ejemplo: 'python -m unittest -f test_core'.
    """
    parts, error = _prepare_command(command)
    if error:
        return error
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        done = subprocess.run(
            parts, cwd=PROJECT_DIR, capture_output=True, text=True, timeout=180, env=env
        )
    except subprocess.TimeoutExpired:
        return "Timeout (180 s)."
    return f"exit code: {done.returncode}\n" + (done.stdout + done.stderr)[-3000:]


def _safe_path(filename: str):
    path = (PROJECT_DIR / filename).resolve()  # si filename es absoluto, manda el absoluto
    try:
        path.relative_to(PROJECT_DIR.resolve())
    except ValueError:
        return None
    return path


@tool("replace_in_file")
def replace_in_file(filename: str, old_text: str, new_text: str) -> str:
    """Reemplaza UN fragmento exacto de un archivo del proyecto por otro texto.
    filename: ruta relativa (ej. 'imgcrypt.py'). old_text: texto EXACTO a cambiar (debe
    aparecer una sola vez; incluí líneas vecinas si hace falta). new_text: el reemplazo.
    Usalo para correcciones chicas en lugar de reescribir el archivo completo.
    """
    path = _safe_path(filename)
    if path is None or path.name.startswith("test_"):
        return "Ruta no permitida: solo archivos del proyecto, y los tests no se tocan."
    if not path.exists():
        return f"El archivo {filename} no existe. Creálo con file_writer_tool."
    text = path.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count == 0:
        return "No encontré old_text. Copialo EXACTO del archivo actual (espacios incluidos)."
    if count > 1:
        return f"old_text aparece {count} veces. Agregá líneas vecinas para que sea único."
    path.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
    return "OK, reemplazo aplicado."


# --- Especificaciones por etapa -------------------------------------------------
SPEC_CORE = """
Archivo a escribir: imgcrypt.py (sin Flask). Es la lógica de cifrado de imágenes.

IMPORTS (usá EXACTAMENTE estos nombres; no existen otros como AES o ChaCha20):
  import io, math, os, secrets, struct
  from cryptography.exceptions import InvalidTag
  from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
  from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
  from PIL import Image
  Image.init()      # (después de los imports; completa Image.MIME)
  math.ceil y math.sqrt van en `math`, NO en `os`.

CONSTANTES Y NOMBRES PÚBLICOS:
  MAGIC = b"IMGC"
  HEADER_LEN = 41       # 4 magic + 1 algoritmo + 16 salt + 12 nonce + 8 largo
  MIN_SEED_CHARS = 8
  ALGORITHMS = {"aes-256-gcm": (1, AESGCM), "chacha20-poly1305": (2, ChaCha20Poly1305)}
  ALGORITHM_LABELS = {"aes-256-gcm": "AES-256-GCM", "chacha20-poly1305": "ChaCha20-Poly1305"}
  DEFAULT_ALGORITHM = "aes-256-gcm"
  class ImgCryptError(ValueError)
  def generate_seed() -> str: return secrets.token_urlsafe(24)

CLAVE (función auxiliar):
  key = Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(seed.strip().encode("utf-8"))

encrypt_image(data: bytes, seed: str, algorithm="aes-256-gcm") -> bytes   (devuelve un PNG)
  1. algorithm no está en ALGORITHMS -> ImgCryptError. len(seed.strip()) < MIN_SEED_CHARS ->
     ImgCryptError("La semilla es demasiado corta.")
  2. Validar que data sea imagen: with Image.open(io.BytesIO(data)) as im: fmt = im.format;
     im.verify(). Si algo falla (cualquier Exception) o fmt es None ->
     ImgCryptError("El archivo no es una imagen válida.")
  3. salt = os.urandom(16); nonce = os.urandom(12); key = (ver CLAVE)
  4. fmt_bytes = fmt.encode("ascii"); plaintext = bytes([len(fmt_bytes)]) + fmt_bytes + data
  5. ct_len = len(plaintext) + 16            # el tag de 16 bytes va al final del cifrado
  6. alg_id, cls = ALGORITHMS[algorithm]
     header = MAGIC + bytes([alg_id]) + salt + nonce + struct.pack(">Q", ct_len)   # 41 bytes
  7. ciphertext = cls(key).encrypt(nonce, plaintext, header)      # el header es el AAD
  8. blob = header + ciphertext
  9. pixels = math.ceil(len(blob) / 3); width = math.ceil(math.sqrt(pixels));
     height = math.ceil(pixels / width)
  10. blob += os.urandom(width * height * 3 - len(blob))           # relleno aleatorio (>= 0)
  11. img = Image.frombytes("RGB", (width, height), blob); guardarlo como PNG en un
      io.BytesIO y devolver los bytes. Prohibido recorrer píxeles con bucles.

decrypt_image(png_data: bytes, seed: str)
  1. seed corta -> ImgCryptError (igual que arriba).
  2. Abrir con Image.open(io.BytesIO(png_data)); si falla -> ImgCryptError("El archivo no es
     una imagen válida."). Si im.format != "PNG" -> ImgCryptError con este texto: "Solo se
     pueden descifrar los PNG generados por esta app; un archivo recomprimido pierde los
     datos." (la palabra "recomprimido" es obligatoria).
  3. raw = im.convert("RGB").tobytes()
  4. len(raw) < HEADER_LEN o raw[:4] != MAGIC -> ImgCryptError("Esta imagen no fue cifrada con
     esta app, o fue modificada.")
  5. alg_id = raw[4]; salt = raw[5:21]; nonce = raw[21:33];
     (ct_len,) = struct.unpack(">Q", raw[33:41])
     alg_id desconocido, ct_len < 17 o HEADER_LEN + ct_len > len(raw) -> ImgCryptError.
  6. header = raw[:HEADER_LEN]; ciphertext = raw[HEADER_LEN:HEADER_LEN + ct_len]
     key = (ver CLAVE) con ese salt
     try: plaintext = cls(key).decrypt(nonce, ciphertext, header)
     except InvalidTag: raise ImgCryptError("Semilla incorrecta, o la imagen cifrada fue
     modificada.")
  7. n = plaintext[0]; fmt = plaintext[1:1+n].decode("ascii"); data = plaintext[1+n:]
  8. mimetype = Image.MIME.get(fmt, "application/octet-stream")
     extension = ".jpg" si fmt == "JPEG", si no "." + fmt.lower()
  9. Devolver un objeto con atributos: data, format (=fmt), mimetype, extension
     (una dataclass o una clase simple).
"""

SPEC_WEB = """
Archivos a escribir: app.py y templates/index.html. imgcrypt.py YA EXISTE y funciona: no lo
modifiques. API que podés usar de imgcrypt:
  imgcrypt.encrypt_image(data: bytes, seed: str, algorithm: str) -> bytes (PNG)
  imgcrypt.decrypt_image(png_data: bytes, seed: str) -> objeto con .data .mimetype .extension
  imgcrypt.ImgCryptError (subclase de ValueError; str(exc) es el mensaje para el usuario)
  imgcrypt.ALGORITHM_LABELS (dict clave -> texto), imgcrypt.DEFAULT_ALGORITHM

app.py (Flask; variable de módulo `app`):
  - import io, os, secrets; from flask import Flask, abort, render_template, request, send_file
  - app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
  - Resultados SOLO en memoria: un dict global token -> (bytes, mimetype, filename);
    token = secrets.token_urlsafe(16). Nada se escribe a disco.
  - Helper para renderizar: render_template("index.html",
        algorithms=imgcrypt.ALGORITHM_LABELS, default_algorithm=imgcrypt.DEFAULT_ALGORITHM,
        error=..., result=...)
  - GET /  -> la página (status 200).
  - POST /encrypt (campos de formulario: file, seed, algorithm):
      * sin archivo (request.files.get("file") es None o filename vacío) -> render con
        error="Elegí una imagen primero." y status 400.
      * png = imgcrypt.encrypt_image(file.read(), request.form.get("seed", ""),
        request.form.get("algorithm", imgcrypt.DEFAULT_ALGORITHM))
      * except imgcrypt.ImgCryptError as exc -> render con error=str(exc), status 400.
      * stem = os.path.splitext(os.path.basename(file.filename))[0]
        filename = stem + ".cifrada.png"; guardar en el dict; render con
        result={"kind": "encrypt", "token": token, "filename": filename} (status 200).
  - POST /decrypt (campos: file, seed): igual con imgcrypt.decrypt_image. Si el stem termina
    en ".cifrada", quitarle ese sufijo. filename = stem + ".descifrada" + res.extension.
    Guardar res.data con res.mimetype. result={"kind": "decrypt", ...}.
  - GET /result/<token>: send_file(io.BytesIO(data), mimetype=mimetype) (se muestra en la
    página). Token desconocido -> abort(404).
  - GET /download/<token>: send_file(io.BytesIO(data), mimetype=mimetype,
    as_attachment=True, download_name=filename). Token desconocido -> abort(404).
  - Al final: if __name__ == "__main__": app.run(host="127.0.0.1", port=5000, debug=False)

templates/index.html (HTML simple; en Jinja usá SOLO if/for/variables, nada de filtros ni
funciones inventadas):
  - {% if error %} un bloque que muestre {{ error }}.
  - Formulario 1: action="/encrypt" method="post" enctype="multipart/form-data" con
    <input type="file" name="file">, <input type="password" name="seed"> y un <select
    name="algorithm"> con {% for key, label in algorithms.items() %}<option value="{{ key }}">
    {{ label }}</option>{% endfor %}.
  - Formulario 2: action="/decrypt" mismos campos file y seed (sin algoritmo).
  - {% if result %}: <img src="/result/{{ result.token }}"> y un enlace
    <a href="/download/{{ result.token }}">Descargar {{ result.filename }}</a>.
"""

STAGES = [
    {"name": "core", "files": ["imgcrypt.py"], "tests": "test_core.py", "spec": SPEC_CORE},
    {"name": "web", "files": ["app.py", "templates/index.html"], "tests": "test_web.py",
     "spec": SPEC_WEB},
]


# --- Orquestación ----------------------------------------------------------------
def _read_for_prompt(rel: str) -> str:
    path = PROJECT_DIR / rel
    if not path.exists():
        return "(todavía no existe)"
    text = path.read_text(encoding="utf-8", errors="replace")
    return text if len(text) <= 12000 else text[:12000] + "\n... (recortado)"


def build_description(stage: dict, attempt: int, last_output) -> str:
    module = stage["tests"][:-3]
    tests = (ROOT / stage["tests"]).read_text(encoding="utf-8")
    files = "\n\n".join(
        f"### {rel}\n```\n{_read_for_prompt(rel)}\n```" for rel in stage["files"]
    )
    if last_output is None:
        action = (
            "Escribí cada archivo COMPLETO con file_writer_tool (filename = ruta relativa, "
            "overwrite=True)."
        )
    else:
        action = (
            "Los tests FALLAN. Último resultado:\n```\n" + last_output + "\n```\n"
            "Encontrá la causa de ESTE error y corregila. Para cambios chicos usá "
            "replace_in_file (old_text copiado exacto del archivo actual). Reescribí el "
            "archivo entero solo si está muy roto."
        )
    return (
        f"ETAPA '{stage['name']}', intento {attempt} de {MAX_ATTEMPTS}.\n"
        f"Carpeta del proyecto: {PROJECT_DIR} (run_command ya corre ahí: sin cd ni &&).\n"
        f"Objetivo: que `python -m unittest -f {module}` pase al 100%.\n\n"
        f"ESPECIFICACIÓN:\n{stage['spec']}\n"
        f"TESTS (no se pueden modificar; se restauran solos):\n```python\n{tests}\n```\n\n"
        f"ARCHIVOS ACTUALES:\n{files}\n\n{action}\n"
        f"Al terminar corré `python -m unittest -f {module}` con run_command y reportá la "
        "salida tal cual."
    )


def run_developer(stage: dict, attempt: int, last_output) -> None:
    developer = Agent(
        role="Desarrollador Python senior",
        goal="Hacer que los tests de la etapa pasen, con cambios mínimos y precisos.",
        backstory=(
            "Escribís Python 3.13 en Windows. Seguís la especificación al pie de la letra, "
            "usás solo los nombres de API que la especificación indica y corregís la causa "
            "real del error que muestran los tests. No repetís un comando que ya falló."
        ),
        llm=llm,
        tools=[write_file, replace_in_file, run_command],
        allow_delegation=False,
        max_iter=MAX_ITER,
        verbose=True,
    )
    task = Task(
        description=build_description(stage, attempt, last_output),
        expected_output="Qué cambiaste y la salida final de los tests.",
        agent=developer,
    )
    crew = Crew(
        agents=[developer], tasks=[task], process=Process.sequential, verbose=True,
        output_log_file=str(LOG_DIR / f"crew_{stage['name']}_{attempt}.txt"),
    )
    try:
        crew.kickoff()
    except Exception as exc:  # noqa: BLE001 - un error del LLM no debe tirar todo el script
        log(f"  [!] El agente falló en este intento: {type(exc).__name__}: {exc}")


def run_stage(stage: dict) -> bool:
    log(f"\n=== Etapa '{stage['name']}': {', '.join(stage['files'])} ===")
    last = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        restore_tests()
        ok, out = run_tests(stage["tests"])
        if ok:
            log(f"  Tests OK antes del intento {attempt}.")
            return True
        files_exist = all((PROJECT_DIR / rel).exists() for rel in stage["files"])
        last = out if files_exist else None
        log(f"  Intento {attempt}/{MAX_ATTEMPTS}: tests en rojo.\n---\n{out.strip()}\n---")
        t0 = time.time()
        run_developer(stage, attempt, last)
        log(f"  (el agente tardó {time.time() - t0:.0f} s)")
    restore_tests()
    ok, out = run_tests(stage["tests"])
    log("  Tests OK." if ok else f"  Sigue en rojo tras {MAX_ATTEMPTS} intentos.\n---\n{out.strip()}\n---")
    return ok


if __name__ == "__main__":
    RUN_LOG.write_text("", encoding="utf-8")
    prepare_workspace()
    results = {}
    for stage in STAGES:
        results[stage["name"]] = run_stage(stage)
        if not results[stage["name"]]:
            break
    log("\n=== RESUMEN ===")
    for stage in STAGES:
        log(f"  {stage['name']}: " + {True: "OK", False: "FALLÓ"}.get(results.get(stage["name"]), "no se corrió"))
    sys.exit(0 if all(results.get(s["name"]) for s in STAGES) else 1)
