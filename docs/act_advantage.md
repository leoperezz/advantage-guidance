# Advantage Guidance para ACT en Hanoi

El [paper](https://arxiv.org/abs/2610.19783) entrena un campo de velocidades. Esta adaptación conserva el mecanismo de condicionamiento y lo aplica a secuencias de acciones de ACT. El diagrama muestra un paso del algoritmo y cómo se usa la política al evaluar.

```mermaid
flowchart TD
    D[(Trayectorias offline)] --> B["Muestrear estados y chunks reales de H acciones"]
    B --> Q["Dos críticos Q aprenden el retorno con bootstrap de V"]
    B --> V["V ajusta el expectil del mínimo de los Q objetivo"]
    B --> BC["Imitación sin condición con acciones reales"]
    BC -. "Política actual sin gradiente" .-> K["Generar K alternativas por estado"]
    B --> G["Agrupar una acción real y K alternativas por estado"]
    K --> G
    G --> A["A = mínimo de Q objetivo menos V"]
    T["Críticos objetivo"] --> A
    T --> V
    V -. "V actual" .-> A
    A --> Y["Normalizar dentro del grupo y añadir ruido gaussiano"]
    Y --> E["MLP del escalar y modulación AdaLN"]
    G --> C["Pérdida condicional sobre todos los candidatos"]
    E --> C
    BC -. "Referencia sin gradiente" .-> C
    Q --> U["Actualizar redes y promediar críticos objetivo"]
    V --> U
    BC --> U
    C --> U
    U --> T
    U -->|Siguiente paso| B
    U -->|Evaluar| P["Base + w por la diferencia entre condiciones +1 y -1"]
    P --> S["Ejecutar el chunk y volver a observar"]
```

## Qué aprende cada red

1. [main.py](../main.py) toma secuencias del dataset. En offline no se agregan transiciones. La fase online opcional de JAX añade experiencia real y permite mezclar datos offline y online a partes iguales con balanced_sampling. El entrenador PyTorch es offline.
2. [IQL y actor JAX](../agents/advantage_guidance.py) usan las redes actuales para calcular las pérdidas en cada iteración. Para un chunk completo el objetivo TD es la suma descontada de recompensas más γᴴ por la máscara de continuación y V del estado siguiente. V ajusta el expectil 0.9 del mínimo de ambos Q objetivo. Solo las acciones reales entrenan Q y V. La tasa de actualización del objetivo es 0.005. JAX promedia con el crítico previo al paso y PyTorch con el recién actualizado.
3. [Advantage Guidance en PyTorch](../policies/advantage_guidance.py) calcula las etiquetas sin gradiente. Para cada estado, y = (A − media) / (desviación + ε) + ruido. Como V es común a los candidatos, desaparece al centrar. Sigue siendo clave para el objetivo TD. Con K = 1, salvo empates o diferencias diminutas, las etiquetas antes del ruido son +1 y −1. La acción real puede recibir cualquiera de las dos. En Hanoi el ruido tiene desviación 0.1.
4. En [JAX](../utils/networks.py), con ruido inicial ξ y tiempo t, el actor recibe la observación, la acción interpolada (1−t)ξ + ta y el tiempo codificado. Aprende a predecir a−ξ mediante error cuadrático. La velocidad condicional suma la velocidad base sin gradiente y un residual modulado por AdaLN. En inferencia se integra el campo guiado por Euler desde ruido. La configuración por defecto usa siete candidatos imaginados y diez pasos de integración.
5. En [ACT](../policies/act/actor.py), la base aprende con L1 en pasos válidos y KL del VAE. Para la rama condicional se ejecuta ACT en evaluación con latente cero y sin gradientes. Se capturan los tokens justo antes de action_head. El MLP 1 → 128 → 128 codifica una etiqueta por chunk. Dos capas aplican GELU después de (1 + escala) × LayerNorm(x) + sesgo. Cada proyección de escala y sesgo empieza en cero. La salida predice una corrección de cada acción. La pérdida total del actor es L1 condicional + 0.1 × pérdida base. La guía se aplica una vez al chunk. El actor usa RGB, propiocepción e instrucción. Los críticos también ven el estado del simulador durante el entrenamiento.
6. El modo anterior concatena la etiqueta y una bandera al estado. Con adaln_residual esos dos canales permanecen en cero en la base. La etiqueta solo entra por la rama residual. El modo se fija antes de entrenar. Para recuperar un checkpoint anterior usa su configuración original sin la clave nueva.

## Comparación reproducible

Desde la raíz, con el [dataset local de Hanoi](policies.md#hanoi-triple-without-autoreset), usa una carpeta nueva para cada entrenamiento.

```bash
export MUJOCO_GL=egl
.venv/bin/python -m policies.train configs/act_hanoi.yaml --dataset data/hanoi-triple.npz --output exp/hanoi-adaln
.venv/bin/python -m policies.compare_guidance exp/hanoi-adaln/step_30000.pt --dataset data/hanoi-triple.npz --episodes 30 --weights 0 0.5 1 1.5
```

Cada peso usa los mismos reinicios, empezando en train.seed. Reserva semillas distintas de las demostraciones. En este modo w = 0 aísla la base de imitación. Para comparar arquitecturas, entrena otra copia del YAML con ag.conditioning igual a concat en otra carpeta. En concat la pérdida condicional también actualiza la base. Repite con varias semillas de entrenamiento y reporta éxito por episodio en semillas de prueba separadas de las usadas para elegir w. El recolector actual conserva solo éxitos. Incluir intentos fallidos con recompensas y terminales correctos permitiría estudiar cuánto depende la guía de la cobertura del dataset.

## Continuar con experiencia de la política

Ejecuta los comandos desde la raíz. Si la instalación ya está hecha, puedes saltar `./install.sh`. Estos comandos usan MuJoCo local y el entorno virtual del proyecto.

```bash
./install.sh
export MUJOCO_GL=egl

# 1. Demostraciones del experto y entrenamiento offline.
.venv/bin/python -m policies.collect_hanoi configs/act_hanoi.yaml \
  --episodes 20 --seed 0 --output data/hanoi-expert.npz
.venv/bin/python -m policies.train configs/act_hanoi.yaml \
  --dataset data/hanoi-expert.npz --steps 30000 --output exp/hanoi-offline

# 2. Evalúa la política antes de recolectar experiencia.
.venv/bin/python -m policies.compare_guidance exp/hanoi-offline/step_30000.pt \
  --dataset data/hanoi-expert.npz --episodes 30 --seed 10000 --weights 0 1.5

# 3. Recolecta experiencia ejecutando el checkpoint en MuJoCo.
.venv/bin/python -m policies.collect_hanoi configs/act_hanoi.yaml \
  --checkpoint exp/hanoi-offline/step_30000.pt --dataset data/hanoi-expert.npz \
  --episodes 20 --seed 1000 --weight 1.5 --noise-std 0.03 \
  --output data/hanoi-policy-r1.npz

# 4. Continúa desde el checkpoint con expert data y replay.
.venv/bin/python -m policies.train configs/act_hanoi.yaml \
  --dataset data/hanoi-expert.npz --replay data/hanoi-policy-r1.npz \
  --resume exp/hanoi-offline/step_30000.pt --steps 35000 --output exp/hanoi-r1

# 5. Compara el éxito con las mismas semillas, sin ruido de exploración.
.venv/bin/python -m policies.compare_guidance exp/hanoi-r1/step_35000.pt \
  --dataset data/hanoi-expert.npz --episodes 30 --seed 10000 --weights 0 1.5
```

`--steps` es el contador total. Pasar de 30 000 a 35 000 ejecuta 5 000 actualizaciones nuevas. Con batch size 4, dos muestras provienen del experto y dos del replay. Ambos usan la normalización del dataset experto. La recolección guarda éxitos y fallos, acciones ejecutadas, observaciones y recompensas reales. El límite de tiempo cierra el episodio sin bootstrap. El ruido opcional de la recolección se aplica en unidades de acción del simulador y se mantiene durante cada chunk.

En la segunda ronda, usa el checkpoint de 35 000 para recolectar otro archivo con `--seed 2000`. Luego reanuda ese checkpoint con `--steps 40000` y dos argumentos `--replay`, uno por archivo. Los shards se ponderan por cantidad de chunks, de modo que la mitad de cada batch sigue reservada al experto. El procedimiento alterna bloques de recolección y entrenamiento. Usa semillas de evaluación separadas de las de recolección.
