"""
main_v2.py - CrewAI + LM Studio, con lo que hace que un modelo local termine un proyecto:

1. SPEC cerrada: los agentes no "inventan" la arquitectura, implementan un contrato.
2. Tests como contrato (test_imgcrypt.py): el desarrollador no termina hasta que pasan.
3. Herramienta run_command: el QA y el desarrollador EJECUTAN cosas en vez de opinar.
4. Verificación final fuera del LLM: al terminar, este script corre los tests él mismo.
5. LLM configurado explícitamente (temperatura baja, ventana de contexto, iteraciones).

Cambios de la v2.1 (según el primer log de ejecución real):
- run_command ahora tolera "cd ... && comando" y, cuando rechaza algo, dice EXACTAMENTE
  qué comando usar. Antes el agente repitió 5 veces el mismo error y CrewAI lo cortó.
- run_command en Windows dejaba las comillas pegadas a los argumentos: `python -c "import
  app"` ejecutaba un string suelto y devolvía "exit code: 0" SIN importar nada (falso
  positivo que vimos en el log del QA). Corregido.
- Los agentes reciben la ruta absoluta del proyecto: FileReadTool resuelve las rutas
  relativas contra la carpeta desde donde corrés el script, no contra output/.
- La spec incluye los nombres reales de la API de `cryptography` (el modelo había
  inventado `AES` y `ChaCha20` en lugar de `AESGCM` y `ChaCha20Poly1305`).
- context_window_size explícito: CrewAI asumía 8192 tokens porque LM Studio no lo informa.
- Se guarda el log completo en crew_log.txt (para adjuntarlo en vez de copiar la terminal).

Uso (en la carpeta del proyecto, con el venv activado):
    pip install -U crewai crewai-tools pytest
    python main_v2.py
Los archivos se generan en ./output/
"""
from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from crewai_tools import FileReadTool, FileWriterTool

ROOT = Path(__file__).resolve().parent
PROJECT_DIR = ROOT / "output"
PROJECT_DIR.mkdir(exist_ok=True)

# El contrato: los tests que el código generado tiene que pasar.
TESTS_SRC = ROOT / "test_imgcrypt.py"
if TESTS_SRC.exists():
    shutil.copy(TESTS_SRC, PROJECT_DIR / "test_imgcrypt.py")

# --- LLM local ---------------------------------------------------------------
# IMPORTANTE: poné acá el "Context Length" con el que CARGASTE el modelo en LM Studio
# (en la ventana de carga del modelo). Si este número es mayor que el real, LM Studio
# va a truncar o a dar error. Si es menor, CrewAI resume antes de tiempo.
CONTEXT_TOKENS = 16384

# "openai/" le indica a CrewAI (LiteLLM) que hable el protocolo OpenAI-compatible.
# El nombre después de la barra debe coincidir EXACTO con el modelo cargado en LM Studio.
llm = LLM(
    model="openai/qwen_qwen3.6-35b-a3b",
    base_url="http://localhost:1234/v1",
    api_key="not-needed",
    temperature=0.1,  # código: poca creatividad, más consistencia
    context_window_size=CONTEXT_TOKENS,
)

# --- Herramientas ------------------------------------------------------------
write_file = FileWriterTool(base_dir=str(PROJECT_DIR))
read_file = FileReadTool()

_ALLOWED = {"python", "pip", "pytest"}

# "cd <ruta> &&" (o ";") al principio: los modelos lo agregan por costumbre.
_CD_PREFIX = re.compile(r'^\s*cd\s+(?:/d\s+)?(?:"[^"]*"|\S+)\s*(?:&&|;)\s*', re.IGNORECASE)

_HELP = (
    "Ya estás DENTRO de la carpeta del proyecto: no uses cd ni encadenes comandos con && o |. "
    "Un solo comando por llamada. Comandos válidos, por ejemplo:\n"
    "  pip install -r requirements.txt\n"
    "  python -m pytest -q\n"
    '  python -c "import app, imgcrypt"'
)


def _prepare_command(command: str):
    """Devuelve (lista_de_argumentos, None) o (None, mensaje_de_error_accionable)."""
    command = _CD_PREFIX.sub("", command.strip(), count=1)
    if "&&" in command or "||" in command:
        return None, "Comando rechazado: no se puede encadenar comandos. " + _HELP
    try:
        # Se duplican las barras para que shlex (modo posix) no se las "coma" en rutas
        # de Windows, pero siga interpretando bien las comillas.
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
    No uses cd ni &&. Solo se permiten python, pip y pytest. Ejemplos:
    'python -m pytest -q', 'pip install -r requirements.txt', 'python -c "import app"'.
    """
    parts, error = _prepare_command(command)
    if error:
        return error
    try:
        done = subprocess.run(
            parts, cwd=PROJECT_DIR, capture_output=True, text=True, timeout=180
        )
    except subprocess.TimeoutExpired:
        return "Timeout (180 s)."
    output = (done.stdout + done.stderr)[-4000:]  # lo último suele ser lo útil
    return f"exit code: {done.returncode}\n{output}"


# --- Especificación (lo que antes "inventaba" el arquitecto) ------------------
SPEC = """
Proyecto: app Flask LOCAL que cifra y descifra imágenes con una semilla (frase secreta).

Archivos (todos dentro de output/, rutas relativas): requirements.txt, imgcrypt.py,
app.py, templates/index.html. El archivo test_imgcrypt.py YA EXISTE: es el contrato.
Leelo UNA vez con la herramienta de lectura y no lo modifiques.

requirements.txt: Flask>=3.0,<4, Pillow>=10.4, cryptography>=43 (sin versiones viejas:
fallan al compilar en Python 3.13).

API EXACTA de la librería `cryptography` (no inventes otros nombres):
  from cryptography.exceptions import InvalidTag
  from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
  from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
  key = Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(seed_bytes)    # 32 bytes
  ct  = AESGCM(key).encrypt(nonce, plaintext, aad)    # devuelve cifrado + tag(16) al final
  pt  = AESGCM(key).decrypt(nonce, ct, aad)           # lanza InvalidTag si algo no coincide
  (ChaCha20Poly1305 tiene exactamente la misma interfaz; nonce de 12 bytes en ambos.)
Imagen: Image.frombytes("RGB", (ancho, alto), datos) y Image.open(io.BytesIO(...)).

imgcrypt.py (sin Flask adentro):
- encrypt_image(data: bytes, seed: str, algorithm="aes-256-gcm") -> bytes   # PNG de ruido
- decrypt_image(png_data: bytes, seed: str) -> objeto con .data .format .mimetype .extension
- class ImgCryptError(ValueError); generate_seed(); constantes ALGORITHMS (dict con claves
  "aes-256-gcm" y "chacha20-poly1305"), ALGORITHM_LABELS, DEFAULT_ALGORITHM, MIN_SEED_CHARS
  (=8), HEADER_LEN (=41)
- Clave: scrypt a partir de la semilla + salt aleatorio de 16 bytes.
- Se cifran los BYTES ORIGINALES del archivo (precedidos por [1 byte de largo][nombre del
  formato, ej. b"JPEG"]). Header = magic b"IMGC" + 1 byte de algoritmo (1=AES, 2=ChaCha) +
  salt(16) + nonce(12) + largo del cifrado (8 bytes, struct ">Q", incluye el tag).
  El header va como AAD.
- Resultado: PNG RGB rectangular con header + cifrado + relleno aleatorio (os.urandom).
  ancho = ceil(sqrt(ceil(bytes/3))). Usar Image.frombytes, NUNCA bucles pixel por pixel.
- Decrypt: validar magic y largos; semilla incorrecta o datos alterados -> ImgCryptError con
  el texto "Semilla incorrecta"; si el archivo no es PNG, el texto debe contener "recomprimido".

app.py: rutas GET /, POST /encrypt, POST /decrypt, GET /result/<token>,
GET /download/<token>. Resultados solo en memoria (sin escribir a disco), host 127.0.0.1,
debug=False. Variable de módulo `app`. Campos del formulario: file, seed, algorithm.
Errores de ImgCryptError -> respuesta con status 400 y el mensaje en la página.
La descarga usa el nombre "<nombre>.cifrada.png" al cifrar y "<nombre>.descifrada<ext>"
al descifrar. La página de resultado incluye un enlace /download/<token>.

templates/index.html: dos formularios (cifrar con semilla + algoritmo, descifrar con
semilla), mensaje de error, vista previa del resultado y botón de descarga. Sin filtros
Jinja inventados (no existe b64encode).

Criterio de terminado: `python -m pytest -q` dentro de output/ pasa al 100%.
"""

# --- Agentes -----------------------------------------------------------------
developer = Agent(
    role="Desarrollador Python senior",
    goal="Implementar la especificación y no parar hasta que todos los tests pasen.",
    backstory=(
        f"La carpeta del proyecto es {PROJECT_DIR}. Para LEER archivos usá siempre la ruta "
        f"absoluta completa (ej.: {PROJECT_DIR / 'imgcrypt.py'}); las rutas relativas fallan. "
        "Trabajás en un proyecto Python 3.13 en Windows. Escribís cada archivo COMPLETO con la "
        "herramienta de escritura (usá overwrite=True al reescribir). Después ejecutás los tests "
        "con run_command, leés el error real, corregís y repetís. run_command ya corre dentro "
        "de la carpeta del proyecto: nunca uses cd ni &&, un comando por llamada. Si un comando "
        "falla, leé el mensaje y cambiá el comando; nunca repitas el mismo comando esperando "
        "otro resultado. Nunca decís que algo funciona sin haber visto los tests pasar en la "
        "salida de run_command."
    ),
    llm=llm,
    tools=[write_file, read_file, run_command],
    allow_delegation=False,
    max_iter=30,
    verbose=True,
)

qa = Agent(
    role="QA Engineer",
    goal="Verificar con evidencia ejecutada que el proyecto cumple la especificación.",
    backstory=(
        f"La carpeta del proyecto es {PROJECT_DIR}. Para LEER archivos usá siempre la ruta "
        f"absoluta completa (ej.: {PROJECT_DIR / 'app.py'}); las rutas relativas fallan. "
        "No aprobás por leer código. Ejecutás los tests y el import de la app con run_command "
        "(sin cd ni &&, un comando por llamada) y revisás los archivos contra la especificación. "
        "Si algo falla, lo reportás con el error textual y el archivo responsable."
    ),
    llm=llm,
    tools=[read_file, run_command],
    allow_delegation=False,
    max_iter=15,
    verbose=True,
)

# --- Tareas ------------------------------------------------------------------
task_dev = Task(
    description=(
        "Implementá este proyecto siguiendo la especificación al pie de la letra.\n"
        f"Carpeta de trabajo: {PROJECT_DIR}\n"
        "Pasos: 1) leé test_imgcrypt.py; 2) escribí requirements.txt, imgcrypt.py, app.py y "
        "templates/index.html; 3) instalá dependencias con run_command "
        "('pip install -r requirements.txt'); 4) corré 'python -m pytest -q'; 5) corregí hasta "
        "que pase todo.\n\nESPECIFICACIÓN:\n" + SPEC
    ),
    expected_output=(
        "Lista de archivos escritos y la salida textual final de 'python -m pytest -q' "
        "mostrando todos los tests en verde."
    ),
    agent=developer,
)

task_qa = Task(
    description=(
        "De forma independiente: 1) corré 'python -m pytest -q'; 2) corré "
        "'python -c \"import app, imgcrypt\"'; 3) leé imgcrypt.py y app.py y verificá que cumplan "
        "la especificación (scrypt, AEAD con AAD, sin bucles por píxel, debug=False, host "
        "127.0.0.1). Responde PASS o FAIL con la evidencia textual."
    ),
    expected_output="PASS o FAIL, con la salida de los tests y una lista de hallazgos.",
    agent=qa,
    context=[task_dev],
)

crew = Crew(
    agents=[developer, qa],
    tasks=[task_dev, task_qa],
    process=Process.sequential,
    verbose=True,
    output_log_file="crew_log.txt",  # si tu versión de crewai lo rechaza, borrá esta línea
)

if __name__ == "__main__":
    print("Iniciando agentes...")
    result = crew.kickoff()
    print("\nResultado del equipo:\n", result)

    # Verificación final que NO depende de lo que digan los LLM.
    print("\nVerificación independiente (pytest):")
    check = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=PROJECT_DIR, capture_output=True, text=True
    )
    print(check.stdout[-2000:] or check.stderr[-2000:])
    print("OK: los tests pasan." if check.returncode == 0 else "FALLO: revisá la salida de arriba.")