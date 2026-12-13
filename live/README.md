# live/ — Bots que operan con dinero real

Todo lo que hay acá **firma transacciones y manda órdenes a un exchange**. Es
una categoría distinta del resto del repo y conviene tenerlo presente:

| Carpeta | Qué es | Riesgo |
|---------|--------|--------|
| `src/quant_research/` | Librería de investigación | Ninguno |
| `accelerator/` | Notebooks de aprendizaje | Ninguno |
| `examples/` | Scripts de ejemplo, offline | Ninguno |
| **`live/`** | **Bots conectados a un exchange** | **Puede perder dinero** |

Nada de `live/` se importa desde la librería ni desde los notebooks. La
dependencia va en un solo sentido, y de hecho hoy no va en ninguno: los bots son
autónomos a propósito, para que un refactor de la librería no pueda romper algo
que está operando.

## `hyperliquid/`

Bot de Hyperliquid que opera a intervalos fijos con un modelo de regresión lineal
sobre features autorregresivos. Ver [`hyperliquid/README.md`](hyperliquid/README.md)
para el detalle.

| Módulo | Responsabilidad |
|--------|-----------------|
| `main.py` | Loop asyncio, WebSocket, reconexión con backoff, ejecución sincronizada a los límites del intervalo |
| `stream.py` | `Tick`, ventana deslizante, retornos logarítmicos en streaming |
| `models.py` | Envoltorio del modelo entrenado |
| `strategy.py` | `BasicTakerStrat`: predecir → decidir → ejecutar |
| `hl.py` | Cliente de Hyperliquid: velas, cuenta, órdenes |
| `research.py`, `research.ipynb` | Entrenamiento y backtest offline del modelo |

Licencia propia (MIT), preservada en `hyperliquid/LICENSE`.

### Dónde encaja en el material

Este bot es el **gemelo en producción** de
[`accelerator/03_ml_strategy/03-implementation.ipynb`](../accelerator/03_ml_strategy/03-implementation.ipynb).
El notebook enseña el patrón — interfaz `Tick`, ventana deslizante, estrategia
taker, exchange abstracto — contra un exchange de mentira. Acá está el mismo
patrón contra uno real, con lo que el notebook no puede mostrar: reconexión,
sincronización horaria, manejo de secretos y errores de la API.

Leer los dos en ese orden es la forma más rápida de entender qué separa un
backtest de un sistema que opera.

## Requisitos

```bash
pip install -e ".[live]"
```

Y dos variables de entorno con la cuenta:

```bash
export HL_SECRET="..."   # clave privada que firma las transacciones
export HL_WALLET="0x..." # dirección de la wallet
```

> **Nunca** commitees esas variables ni las pongas en un archivo del repo. El
> código las lee exclusivamente del entorno, y así tiene que quedar.

## Antes de encenderlo

1. Probalo contra **testnet** primero.
2. Empezá con el tamaño de posición más chico que el exchange permita.
3. Miralo operar un ciclo completo antes de dejarlo solo.
4. Tené a mano cómo apagarlo y cómo cerrar posiciones a mano.

El material del `accelerator/` explica por qué un backtest rentable no garantiza
nada de esto — en particular
[`05_adaptive_models/`](../accelerator/05_adaptive_models), sobre lo que pasa
cuando el mercado deja de comportarse como en el entrenamiento.
