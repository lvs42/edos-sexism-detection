# Detección explicable de sexismo online (SemEval-2023 Task 10, EDOS)

[Español](#español) · [English](#english)

---

## Español

### Qué problema resuelve

La moderación automática de contenido suele limitarse a decir si un mensaje es ofensivo o no. La tarea **EDOS** (*Explainable Detection of Online Sexism*, SemEval-2023 Task 10) pide además **explicar qué tipo de sexismo** contiene, con tres niveles jerárquicos:

- **Tarea A.** Binaria: `sexist` / `not sexist`.
- **Tarea B.** Categoría (4 clases): *threats*, *derogation*, *animosity*, *prejudiced discussions*.
- **Tarea C.** Vector fino (11 clases), por ejemplo *descriptive attacks*, *casual use of gendered slurs*, *supporting systemic discrimination*…

El proyecto compara modelos clásicos y Transformers, enfoques **directos** y **jerárquicos**, y estrategias de balanceo. Termina con una **interfaz Gradio** que encadena los tres modelos.

### Datos

- [EDOS](https://github.com/rewire-online/edos) (Kirk et al., 2023), con licencia **CC0-1.0**. Son 20 000 publicaciones de Gab y Reddit etiquetadas, con su partición oficial `train/dev/test`.
- Los datos **no se incluyen** en el repositorio. Se descargan con `download_data.py`.
- Se usa `edos_labelled_aggregated.csv` (una etiqueta por texto). Los ficheros sin etiquetar de 1M posts de Gab y Reddit solo se exploran.

> ⚠️ El dataset y algunas salidas del notebook contienen lenguaje sexista y ofensivo, propio de la tarea.

### Enfoque

1. **Preprocesado y EDA.** Distribución de etiquetas en los tres niveles, con un fuerte desbalanceo (≈ 76 % `not sexist`), y variantes de limpieza conservando o eliminando emojis.
2. **Balanceo.** Datos originales, `class_weight="balanced"`, *undersampling* y *oversampling*.
3. **Modelos.**
   - Clásicos sobre TF-IDF: SVC/LinearSVC, regresión logística, Naive Bayes (multinomial y Bernoulli), árbol de decisión y *bagging*.
   - Transformers: DistilBERT combinado con TF-IDF (TensorFlow) y una variante con plantilla tipo *prompt*; RoBERTa-base con *fine-tuning* (`AutoModelForSequenceClassification` + `Trainer`).
4. **Enfoques.**
   - *Directo*: un modelo por tarea con todas las clases, incluida `none`.
   - *Jerárquico*: A decide si el texto es sexista y, solo en ese caso, B y C clasifican entre las clases sexistas. Se evalúan dos variantes: *oracle* (B/C sobre los textos realmente sexistas) y *completa* (los errores de A se propagan).
5. **Métrica principal.** F1 macro sobre el *split* oficial **dev**, porque la *accuracy* es engañosa con este desbalanceo.
6. **Sistema final e interfaz.** A = LinearSVC balanceado, B = RoBERTa-base (4 clases) y C = RoBERTa-base (11 clases), integrados en Gradio.

### Resultados

Todas las métricas son del *split* oficial **dev** (2000 textos) y están tomadas de las salidas del notebook.

| Tarea | Mejor modelo | Enfoque | Accuracy | F1 macro |
|---|---|---|---:|---:|
| A | DistilBERT + TF-IDF (sin balanceo) | Directo | 0.8525 | **0.8019** |
| A | DistilBERT + plantilla *prompt* | Directo | 0.8320 | 0.7603 |
| A | SVC + *oversampling* (con emojis), mejor clásico | Directo | — | 0.7270 |
| B | Regresión logística `balanced` | Directo | 0.6690 | 0.3865 |
| B | LinearSVC (A) + regresión logística `balanced` (B) | Jerárquico completo | 0.7165 | 0.3909 |
| B | LinearSVC (A) + **RoBERTa-base** (B) | Jerárquico completo | 0.7325 | **0.4362** |
| C | Regresión logística `balanced` | Directo | 0.5930 | 0.2106 |
| C | **RoBERTa-base** (solo textos sexistas) | Jerárquico *oracle* | 0.5267 | 0.3669 |
| C | LinearSVC (A) + **RoBERTa-base** (C) | Jerárquico completo | 0.7155 | **0.2550** |

Conclusiones:

- Los Transformers son los mejores en las tres tareas.
- El enfoque jerárquico supera al directo en B y C, porque evita que la clase `none` domine el entrenamiento de los clasificadores específicos.
- En el sistema completo, los errores de A se propagan: el F1 macro de C baja de 0.37 (*oracle*) a 0.26.
- Las clases muy minoritarias de C (por ejemplo, *threats of harm*, con 8 ejemplos en dev) prácticamente no se aprenden.
- Las pruebas manuales con la interfaz muestran que el sistema detecta bien el sexismo explícito, pero falla con frases implícitas o basadas en estereotipos (*"She only got the job because of her looks"*).

### Cómo reproducirlo

Requisitos: Python 3.12. Para entrenar los Transformers hace falta **GPU** (el notebook se ejecutó en Google Colab con GPU). En CPU solo son viables la parte de datos y los modelos clásicos.

```bash
git clone https://github.com/lvs42/edos-sexism-detection.git
cd edos-sexism-detection
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
python download_data.py          # datos etiquetados (~15 MB); usa --all para incluir los 1M posts sin etiquetar (~195 MB)
jupyter notebook edos_sexism_detection.ipynb
```

- Lanza Jupyter desde la raíz del repositorio. El notebook lee `data/` y guarda los modelos finales en `models_finales/`; las dos carpetas están excluidas de git.
- La celda `%pip` del principio está pensada para Colab: desinstala y reinstala las versiones fijadas. Si ya has instalado `requirements.txt`, puedes saltarla.
- **Colab:** descomenta las líneas `drive.mount(...)` y ajusta `BASE_DIR` a tu carpeta de Drive.
- Los pesos entrenados (RoBERTa, unos 500 MB por modelo) no se publican. Para usar la interfaz hay que ejecutar antes el entrenamiento y la celda que guarda los modelos finales.

### Limitaciones

- Solo se evalúa sobre **dev**; no se reportan resultados sobre el *split* de test oficial.
- Una única ejecución por configuración (sin varias semillas).
- Por falta de memoria en Colab no se pudo entrenar RoBERTa con los datos balanceados por *oversampling* para la Tarea C.
- El sistema final usa LinearSVC como modelo A, no el mejor modelo de la Tarea A (DistilBERT + TF-IDF). La justificación está en el notebook. Como los errores de A se propagan, este es el principal punto de mejora.
- Las salidas guardadas conservan rutas de Google Drive de la ejecución original en Colab y enlaces `gradio.live` ya caducados.
- Las imágenes de las salidas se han recomprimido para reducir el tamaño del notebook (de 17 MB a 6 MB). El contenido de las gráficas es el mismo.

### Autoría

**Lucila Vázquez Soriano**. Trabajo de segunda evaluación (bloque 3) de la asignatura *Minería de Textos* del Máster Universitario en Ciencia de Datos (Universidad de Alicante), curso 2025/26.

Dataset: H. R. Kirk, W. Yin, B. Vidgen y P. Röttger. *SemEval-2023 Task 10: Explainable Detection of Online Sexism*. SemEval 2023. [arXiv:2303.04222](https://arxiv.org/abs/2303.04222).

### Licencia

Código bajo licencia [MIT](LICENSE). Los datos de EDOS no se incluyen y mantienen su propia licencia (CC0).

---

## English

### Problem

Automated content moderation usually only says whether a message is offensive. The **EDOS** task (*Explainable Detection of Online Sexism*, SemEval-2023 Task 10) also asks **what kind of sexism** a post contains, across three hierarchical levels:

- **Task A.** Binary: `sexist` / `not sexist`.
- **Task B.** Category (4 classes): threats, derogation, animosity, prejudiced discussions.
- **Task C.** Fine-grained vector (11 classes), e.g. descriptive attacks, casual use of gendered slurs, supporting systemic discrimination…

The project compares classical models and Transformers, **direct** and **hierarchical** approaches, and class-balancing strategies. It ends with a **Gradio interface** that chains the three models.

### Data

- [EDOS](https://github.com/rewire-online/edos) (Kirk et al., 2023), licensed **CC0-1.0**. It contains 20,000 labelled Gab and Reddit posts with an official `train/dev/test` split.
- The data is **not included** in the repository; download it with `download_data.py`.
- `edos_labelled_aggregated.csv` (one label per text) is used. The 1M unlabelled Gab and Reddit posts are only explored.

> ⚠️ The dataset and some notebook outputs contain sexist and offensive language, inherent to the task.

### Approach

1. **Preprocessing and EDA.** Label distribution at all three levels, with strong imbalance (≈ 76% `not sexist`), and cleaning variants that keep or remove emojis.
2. **Balancing.** Original data, `class_weight="balanced"`, undersampling and oversampling.
3. **Models.**
   - Classical models on TF-IDF: SVC/LinearSVC, logistic regression, Naive Bayes (multinomial and Bernoulli), decision tree and bagging.
   - Transformers: DistilBERT combined with TF-IDF (TensorFlow) and a prompt-template variant; RoBERTa-base fine-tuned with `AutoModelForSequenceClassification` + `Trainer`.
4. **Approaches.**
   - *Direct*: one model per task over all classes, including `none`.
   - *Hierarchical*: A decides whether a text is sexist and, only then, B and C classify among the sexist classes. Two variants are evaluated: *oracle* (B/C on the truly sexist texts) and *full* (A's errors propagate).
5. **Main metric.** Macro F1 on the official **dev** split, because accuracy is misleading under this imbalance.
6. **Final system and UI.** A = balanced LinearSVC, B = RoBERTa-base (4 classes) and C = RoBERTa-base (11 classes), wired into Gradio.

### Results

All metrics are on the official **dev** split (2,000 texts) and come from the notebook outputs.

| Task | Best model | Approach | Accuracy | Macro F1 |
|---|---|---|---:|---:|
| A | DistilBERT + TF-IDF (no balancing) | Direct | 0.8525 | **0.8019** |
| A | DistilBERT + prompt template | Direct | 0.8320 | 0.7603 |
| A | SVC + oversampling (with emojis), best classical | Direct | — | 0.7270 |
| B | Logistic regression, balanced | Direct | 0.6690 | 0.3865 |
| B | LinearSVC (A) + balanced logistic regression (B) | Full hierarchical | 0.7165 | 0.3909 |
| B | LinearSVC (A) + **RoBERTa-base** (B) | Full hierarchical | 0.7325 | **0.4362** |
| C | Logistic regression, balanced | Direct | 0.5930 | 0.2106 |
| C | **RoBERTa-base** (sexist texts only) | Hierarchical oracle | 0.5267 | 0.3669 |
| C | LinearSVC (A) + **RoBERTa-base** (C) | Full hierarchical | 0.7155 | **0.2550** |

Takeaways:

- Transformers are the best models on all three tasks.
- The hierarchical approach beats the direct one on B and C, because it stops the `none` class from dominating the training of the specialised classifiers.
- In the full system, A's errors propagate: Task C macro F1 drops from 0.37 (oracle) to 0.26.
- Very rare Task C classes (e.g. *threats of harm*, with 8 examples in dev) are essentially not learned.
- Manual tests with the interface show the system catches explicit sexism well but misses implicit or stereotype-based statements (*"She only got the job because of her looks"*).

### How to reproduce

Requirements: Python 3.12. Training the Transformers needs a **GPU** (the notebook was run on Google Colab with a GPU). On CPU, only the data part and the classical models are practical.

```bash
git clone https://github.com/lvs42/edos-sexism-detection.git
cd edos-sexism-detection
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
python download_data.py          # labelled data (~15 MB); add --all for the 1M unlabelled posts (~195 MB)
jupyter notebook edos_sexism_detection.ipynb
```

- Launch Jupyter from the repository root. The notebook reads `data/` and saves the final models to `models_finales/`; both folders are git-ignored.
- The `%pip` cell at the top is meant for Colab: it uninstalls and reinstalls the pinned versions. If you already installed `requirements.txt`, you can skip it.
- **Colab:** uncomment the `drive.mount(...)` lines and point `BASE_DIR` at your Drive folder.
- Trained weights (RoBERTa, about 500 MB per model) are not published. To use the interface, first run the training and the cell that saves the final models.

### Limitations

- Evaluation is on **dev** only; no results are reported on the official test split.
- One run per configuration (no multiple seeds).
- Because of Colab memory limits, RoBERTa could not be trained on the oversampled data for Task C.
- The final system uses LinearSVC as model A, not the best Task A model (DistilBERT + TF-IDF); the reasoning is in the notebook. Since A's errors propagate, this is the main area for improvement.
- The saved outputs keep Google Drive paths from the original Colab run and `gradio.live` links that have since expired.
- Output images were recompressed to shrink the notebook (from 17 MB to 6 MB). The plots show the same content.

### Author

**Lucila Vázquez Soriano**. Second-assessment project (block 3) for the *Text Mining* course of the MSc in Data Science (University of Alicante), 2025/26.

Dataset: H. R. Kirk, W. Yin, B. Vidgen and P. Röttger. *SemEval-2023 Task 10: Explainable Detection of Online Sexism*. SemEval 2023. [arXiv:2303.04222](https://arxiv.org/abs/2303.04222).

### License

Code released under the [MIT License](LICENSE). The EDOS data is not included and keeps its own license (CC0).
