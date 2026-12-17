"""Orquestador concurrente de modelos (simulado). Requiere Python 3.12+."""

import asyncio
import logging
import random

TIMEOUT_SEGUNDOS = 2.0
MAX_CONCURRENTES = 2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("orquestador")


# --- Paso 2: simulación de llamadas -----------------------------------------

async def llamar_modelo(nombre: str, latencia: float) -> str:
    """Simula una llamada de red a un modelo sin bloquear el event loop."""
    log.info("INICIO   %s (latencia %.1fs)", nombre, latencia)
    try:
        await asyncio.sleep(latencia)
    except asyncio.CancelledError:
        log.warning("CANCELADA %s", nombre)
        raise  # siempre se relanza para que el timeout funcione
    log.info("FIN      %s", nombre)
    return f"Respuesta de {nombre}"


async def gpt_4_call() -> str:
    return await llamar_modelo("GPT-4", 1.0)


async def claude_3_call() -> str:
    return await llamar_modelo("Claude-3", 1.5)


async def local_llama_call() -> str:
    # Supera el timeout a propósito para demostrar el manejo del error
    return await llamar_modelo("Llama local", 3.0)


# --- Pasos 3 y 4: orquestación y resiliencia --------------------------------

async def orquestar() -> dict[str, str | None]:
    """Lanza los tres modelos a la vez con un límite total de 2 segundos.

    Devuelve las respuestas que llegaron a tiempo; None para las que no.
    """
    tareas = {
        "GPT-4": asyncio.create_task(gpt_4_call()),
        "Claude-3": asyncio.create_task(claude_3_call()),
        "Llama local": asyncio.create_task(local_llama_call()),
    }

    try:
        async with asyncio.timeout(TIMEOUT_SEGUNDOS):
            await asyncio.gather(*tareas.values())
    except TimeoutError:
        log.error("TimeoutError: se superó el límite total de %.1fs", TIMEOUT_SEGUNDOS)

    # Al guardar las tareas, no se pierden las que sí terminaron
    return {
        nombre: None if tarea.cancelled() else tarea.result()
        for nombre, tarea in tareas.items()
    }


# --- Paso 5: control de flujo con semáforo ----------------------------------

async def llamada_limitada(numero: int, semaforo: asyncio.Semaphore) -> str | None:
    """Espera turno en el semáforo y aplica el timeout a esta llamada."""
    nombre = f"Simulación {numero:02d}"
    async with semaforo:
        # El timeout empieza al obtener el turno: la espera en cola no cuenta
        try:
            async with asyncio.timeout(TIMEOUT_SEGUNDOS):
                return await llamar_modelo(nombre, random.uniform(0.3, 1.0))
        except TimeoutError:
            log.error("TimeoutError en %s", nombre)
            return None


async def simular_con_semaforo(total: int = 10) -> list[str | None]:
    semaforo = asyncio.Semaphore(MAX_CONCURRENTES)
    return await asyncio.gather(
        *(llamada_limitada(i, semaforo) for i in range(1, total + 1))
    )


async def main() -> None:
    log.info("=== Parte 1: tres modelos en paralelo ===")
    resultados = await orquestar()
    for nombre, respuesta in resultados.items():
        log.info("%-12s -> %s", nombre, respuesta or "sin respuesta (timeout)")

    log.info("=== Parte 2: 10 llamadas, máximo %d a la vez ===", MAX_CONCURRENTES)
    respuestas = await simular_con_semaforo(10)
    completadas = sum(r is not None for r in respuestas)
    log.info("Completadas: %d/%d", completadas, len(respuestas))
    log.info("El programa terminó correctamente.")


if __name__ == "__main__":
    asyncio.run(main())
