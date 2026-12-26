import os
from crewai import Agent, Crew, Process, Task
from crewai_tools import FileWriterTool

# 1. Configurar las variables de entorno nativas para LM Studio
os.environ["OPENAI_API_BASE"] = "http://localhost:1234/v1"
os.environ["OPENAI_API_KEY"] = "not-needed"
os.environ["OPENAI_MODEL_NAME"] = "qwen_qwen3.6-35b-a3b"

# 2. Instanciar la herramienta limitándola al directorio actual de trabajo (CWD)
file_writer_tool = FileWriterTool(base_dir=os.getcwd())

# 3. Definir los Agentes
planner = Agent(
    role="Arquitecto de Software",
    goal="Diseñar la estructura exacta para la app Flask de cifrado de imágenes.",
    backstory="Eres un arquitecto técnico directo y conciso.",
    verbose=True
)

developer = Agent(
    role="Desarrollador Python",
    goal="Escribir y guardar físicamente los archivos del proyecto (requirements.txt, app.py, templates/index.html) usando FileWriterTool dentro del directorio actual.",
    backstory="Eres un programador autónomo que utiliza herramientas de escritura para materializar el código en el disco.",
    tools=[file_writer_tool],
    verbose=True
)

tester = Agent(
    role="QA Engineer",
    goal="Validar que la estructura y lógica de los archivos creados sean correctas.",
    backstory="Verificas que todo el código sea coherente y funcional.",
    verbose=True
)

# 4. Tareas estructuradas
task_plan = Task(
    description="Define brevemente los tres archivos necesarios: requirements.txt, app.py y templates/index.html.",
    expected_output="Estructura clara de archivos.",
    agent=planner
)

task_code = Task(
    description="Utiliza la herramienta FileWriterTool especificando únicamente el nombre del archivo ('requirements.txt', 'app.py', 'templates/index.html') para guardarlos directamente en el directorio de trabajo.",
    expected_output="Archivos escritos y guardados exitosamente en el disco.",
    agent=developer
)

task_test = Task(
    description="Inspecciona los archivos generados y da el visto bueno técnico.",
    expected_output="Reporte de validación aprobado.",
    agent=tester
)

# 5. Ensamblar la tripulación
autonomus_crew = Crew(
    agents=[planner, developer, tester],
    tasks=[task_plan, task_code, task_test],
    process=Process.sequential,
    verbose=True
)

if __name__ == "__main__":
    print("🚀 Iniciando agentes con control de directorio local...")
    result = autonomus_crew.kickoff()
    print("\n\n✨ ¡Proceso finalizado!\n", result)