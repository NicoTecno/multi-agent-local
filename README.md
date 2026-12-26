# multi-agent-local

Experimento: lograr que un modelo local (LM Studio), manejado con CrewAI, termine un proyecto pequeño con tests. El encargo es una app web en Flask que cifra imágenes.

## Versiones

- `main.py`: primer intento.
- `main_v2.py`: especificación cerrada, tests como contrato y verificación final fuera del modelo.
- `main_v3.py`: el control del proceso pasa a Python. Se trabaja por etapas, los tests los corre el script, cada reintento arranca con contexto limpio y los tests se restauran antes de cada corrida.

Lo que se aprendió está anotado al principio de `main_v3.py`.

## Ejecutarlo

Con LM Studio y su servidor local encendidos:

```bash
python -m venv venv
venv\Scripts\activate
pip install -U crewai crewai-tools
python main_v3.py
```

El resultado se escribe en `output/`, que no se versiona.
