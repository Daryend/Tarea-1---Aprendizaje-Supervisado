# %% [markdown]
# # Tarea Complementaria · Aprendizaje Supervisado
# ## Predicción de renuncia de empleados (próximos 6 meses)
#
# **Estructura del notebook**
# 1. Creación del dataset (con lógica de generación coherente)
# 2. Análisis exploratorio (EDA)
# 3. Modelado: Regresión Logística, Random Forest, Gradient Boosting
# 4. Optimización: Cross-Validation (k=5) + GridSearchCV
# 5. Comparación modelo base vs optimizado y conclusiones
#
# Todos los gráficos se guardan automáticamente en la carpeta `graficos/`
# (junto a este archivo) y el dataset en `dataset_renuncia_empleados.csv`.

# %%
# ============================================================
# 0. IMPORTS Y CONFIGURACIÓN GENERAL
# ============================================================
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

SEED = 42          # semilla global: hace que todo sea reproducible
N_JOBS = -1        # núcleos para GridSearch/RF (pon 1 si te da problemas en tu PC)

# Carpeta base = donde está este archivo (o la carpeta actual si es notebook)
try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd()
CARPETA_GRAFICOS = BASE / "graficos"
CARPETA_GRAFICOS.mkdir(exist_ok=True)


def guardar_figura(nombre):
    """Guarda la figura actual en /graficos y la muestra."""
    plt.tight_layout()
    plt.savefig(CARPETA_GRAFICOS / nombre, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


print("Carpeta de trabajo:", BASE)

# # 1. CREACIÓN DEL DATASET
# ============================================================
# 1.1 GENERADOR DE DATASET COHERENTE
# ============================================================
def sigmoide(z):
    return 1.0 / (1.0 + np.exp(-z))


INTENSIDAD = 1.6   # qué tan fuertes son las relaciones causales (mayor = señal más clara)


def generar_dataset(n=1500, tasa_renuncia=0.22, seed=SEED):
    """Genera un dataset de empleados con relaciones internas verosímiles."""
    rng = np.random.default_rng(seed)

    # --- Edad (22 a 60), concentrada entre 28 y 45 ---------------------------
    edad = np.clip(np.round(rng.normal(36, 9, n)), 22, 60).astype(int)

    # --- R1: años en la empresa limitados por la edad (desde los 22) y máx. 20
    max_antig = np.minimum(20, edad - 22)
    fraccion = rng.beta(1.3, 2.2, n)                 # más gente nueva que antigua
    años = np.round(fraccion * max_antig).astype(int)

    # --- R2: puesto latente según experiencia (no se guarda como columna) ----
    score_exp = 0.5 * años + 0.25 * (edad - 22) + rng.normal(0, 2.0, n)
    puesto = np.digitize(score_exp, [3.5, 7.0, 10.5, 14.0])   # 0..4
    # 0=Junior, 1=Semi-senior, 2=Senior, 3=Líder, 4=Gerente

    # --- R3: salario según puesto y antigüedad, con ruido de equidad ---------
    base_salario = np.array([650, 1000, 1500, 2200, 3600])[puesto]
    salario_esperado = base_salario * (1 + 0.012 * años)
    equidad = rng.normal(0, 0.15, n)       # >0 = gana más de lo justo, <0 = gana menos
    salario = np.round(salario_esperado * np.exp(equidad), -1)
    salario = np.clip(salario, 470, None)  # ≈ salario básico unificado

    # --- R4: horas extra por semana (más en puestos altos) -------------------
    lam_horas = np.array([2.0, 3.0, 4.5, 5.5, 6.0])[puesto]
    horas_extra = np.clip(rng.poisson(lam_horas) + rng.binomial(1, 0.10, n) * rng.integers(4, 9, n), 0, 20)

    # --- R5: proyectos por año ------------------------------------------------
    proyectos = np.clip(1 + rng.poisson(1.8 + 0.25 * horas_extra + 0.4 * puesto), 1, 10)

    # --- R6: distancia casa-trabajo (log-normal) -----------------------------
    distancia = np.clip(np.round(rng.lognormal(np.log(12), 0.8, n)), 1, 80).astype(int)

    # --- R7: capacitaciones por año ------------------------------------------
    lam_cap = np.array([2.2, 2.0, 1.6, 1.4, 1.2])[puesto]
    capacitaciones = np.clip(rng.poisson(lam_cap), 0, 5)

    # --- R8: última evaluación de desempeño (0-1) ----------------------------
    evaluacion = 0.55 + 0.03 * capacitaciones + 0.004 * np.minimum(años, 10) + rng.normal(0, 0.13, n)
    evaluacion = np.round(np.clip(evaluacion, 0, 1), 2)

    # --- R9: ascenso en los últimos 2 años -----------------------------------
    p_asc = sigmoide(-2.3 + 3.0 * (evaluacion - 0.6) + 0.15 * np.minimum(años, 8))
    ascenso = (rng.random(n) < p_asc).astype(int)
    ascenso[años < 1] = 0                      # no se puede ascender sin haber cumplido 1 año

    # --- R10: satisfacción laboral (1 a 5) -----------------------------------
    sat_latente = (3.6
                   + 4.0 * equidad                          # salario justo -> más feliz
                   + 0.5 * ascenso
                   - 0.06 * horas_extra
                   - 0.012 * distancia
                   - 0.12 * np.maximum(proyectos - 6, 0)    # sobrecarga de proyectos
                   + 0.5 * (evaluacion - 0.6)
                   + rng.normal(0, 0.7, n))
    satisfaccion = np.clip(np.round(sat_latente), 1, 5).astype(int)

    # --- R11 + R12: probabilidad de renuncia (modelo logístico + interacciones)
    z = (-1.0 * (satisfaccion - 3)
         + 0.09 * (horas_extra - 4)
         + 0.025 * (distancia - 12)
         - 2.5 * equidad
         - 0.7 * ascenso
         - 0.25 * (capacitaciones - 2)
         + 1.0 * np.exp(-años / 2.0)                        # los recién llegados se van más
         + 0.45 * np.maximum(proyectos - 7, 0)
         - 0.02 * (edad - 36)
         + 1.0 * ((satisfaccion <= 2) & (horas_extra >= 8))  # burnout
         + 1.2 * ((evaluacion > 0.70) & (equidad < -0.10)))  # talento mal pagado se va
    z = INTENSIDAD * z + rng.normal(0, 0.3, n)               # R13: ruido pequeño (la vida real no es 100% determinista)

    # R14: buscamos el intercepto que deja la tasa de renuncia en ~ tasa_renuncia
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoide(z + mid).mean() > tasa_renuncia:
            hi = mid
        else:
            lo = mid
    prob_renuncia = sigmoide(z + (lo + hi) / 2)
    renuncia = (rng.random(n) < prob_renuncia).astype(int)

    df = pd.DataFrame({
        "edad": edad,
        "años_en_empresa": años,
        "salario_mensual": salario.astype(int),
        "horas_extra_semana": horas_extra,
        "satisfaccion_laboral": satisfaccion,
        "num_proyectos_año": proyectos,
        "distancia_casa_trabajo_km": distancia,
        "ultima_evaluacion_desempeño": evaluacion,
        "capacitaciones_recibidas": capacitaciones,
        "tiene_ascenso_ultimos_2_años": ascenso,
        "renuncia": renuncia,
    })
    return df


df = generar_dataset(n=1500, tasa_renuncia=0.22)
df.to_csv(BASE / "dataset_renuncia_empleados.csv", index=False, encoding="utf-8-sig")
print("Dataset creado:", df.shape)
df.head(10)

# %%
# ============================================================
# 1.2 VERIFICACIONES DE COHERENCIA (demuestran que NO es aleatorio puro)
# ============================================================
assert len(df) >= 300, "Mínimo 300 registros"
assert df.isna().sum().sum() == 0, "No debe haber nulos"
assert df["edad"].between(22, 60).all()
assert df["años_en_empresa"].between(0, 20).all()
assert (df["años_en_empresa"] <= df["edad"] - 22).all(), "Antigüedad incoherente con la edad"
assert df["horas_extra_semana"].between(0, 20).all()
assert df["satisfaccion_laboral"].between(1, 5).all()
assert df["num_proyectos_año"].between(1, 10).all()
assert df["distancia_casa_trabajo_km"].between(1, 80).all()
assert df["ultima_evaluacion_desempeño"].between(0, 1).all()
assert df["capacitaciones_recibidas"].between(0, 5).all()
assert df["tiene_ascenso_ultimos_2_años"].isin([0, 1]).all()
assert df.loc[df["años_en_empresa"] < 1, "tiene_ascenso_ultimos_2_años"].sum() == 0
print("✔ Todas las reglas de rangos y coherencia se cumplen.\n")

print("Relaciones que el dataset DEBE mostrar (tasa de renuncia por grupo):")
print(f"- Satisfacción ≤ 2 : {df[df.satisfaccion_laboral <= 2].renuncia.mean():.1%}   "
      f"| Satisfacción ≥ 4 : {df[df.satisfaccion_laboral >= 4].renuncia.mean():.1%}")
print(f"- Horas extra ≥ 10 : {df[df.horas_extra_semana >= 10].renuncia.mean():.1%}   "
      f"| Horas extra ≤ 2  : {df[df.horas_extra_semana <= 2].renuncia.mean():.1%}")
print(f"- Con ascenso      : {df[df.tiene_ascenso_ultimos_2_años == 1].renuncia.mean():.1%}   "
      f"| Sin ascenso      : {df[df.tiene_ascenso_ultimos_2_años == 0].renuncia.mean():.1%}")
print(f"- Antigüedad < 2   : {df[df.años_en_empresa < 2].renuncia.mean():.1%}   "
      f"| Antigüedad ≥ 8   : {df[df.años_en_empresa >= 8].renuncia.mean():.1%}")
print(f"- Burnout (sat≤2 y horas≥8): {df[(df.satisfaccion_laboral <= 2) & (df.horas_extra_semana >= 8)].renuncia.mean():.1%}")
print(f"\nCorrelación edad vs años_en_empresa: {df['edad'].corr(df['años_en_empresa']):.2f}")
print(f"Correlación años_en_empresa vs salario: {df['años_en_empresa'].corr(df['salario_mensual']):.2f}")

# # 2. ANÁLISIS EXPLORATORIO (EDA)
# ============================================================
# 2.1 ESTADÍSTICAS DESCRIPTIVAS COMPLETAS
# ============================================================
desc = df.describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]).T
desc.to_csv(BASE / "estadisticas_descriptivas.csv", encoding="utf-8-sig")
print(desc.round(2))

# ============================================================
# 2.2 HEATMAP DE CORRELACIÓN + TOP 3 CON LA VARIABLE OBJETIVO
# ============================================================
corr = df.corr(numeric_only=True)
plt.figure(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True,
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Heatmap de correlación entre variables")
guardar_figura("01_heatmap_correlacion.png")

corr_obj = corr["renuncia"].drop("renuncia")
top3 = corr_obj.reindex(corr_obj.abs().sort_values(ascending=False).index).head(3)
print("Las 3 correlaciones más fuertes con 'renuncia':")
for var, val in top3.items():
    print(f"   {var:35s} {val:+.3f}")

# ============================================================
# 2.3 DISTRIBUCIÓN DE LA VARIABLE OBJETIVO (¿balanceado?)
# ============================================================
conteo = df["renuncia"].value_counts().sort_index()
porc = df["renuncia"].value_counts(normalize=True).sort_index() * 100

plt.figure(figsize=(6, 4.5))
ax = sns.countplot(x="renuncia", data=df, palette=["#4C9F70", "#D9534F"])
ax.set_xticklabels(["Se queda (0)", "Renuncia (1)"])
for i, (c, p) in enumerate(zip(conteo, porc)):
    ax.text(i, c + 8, f"{c}  ({p:.1f}%)", ha="center", fontweight="bold")
plt.title("Distribución de la variable objetivo: renuncia")
plt.ylabel("Número de empleados")
guardar_figura("02_distribucion_renuncia.png")

print(f"Clase 0 (se queda): {porc[0]:.1f}%  |  Clase 1 (renuncia): {porc[1]:.1f}%")
print(f"→ El dataset está DESBALANCEADO ({porc[0]:.0f}/{porc[1]:.0f}): hay ~{conteo[0] / conteo[1]:.1f} empleados que se quedan por cada uno que renuncia.")
print("Qué haremos: (1) split estratificado para mantener la proporción en train/test,")
print("             (2) class_weight='balanced' / sample_weight balanceado en los modelos,")
print("             (3) evaluar con Recall, F1 y AUC-ROC, no solo con Accuracy.")

# ============================================================
# 2.4 BOXPLOTS: salario y satisfacción según renuncia
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, col, titulo in zip(axes, ["salario_mensual", "satisfaccion_laboral"],
                           ["Salario mensual (USD)", "Satisfacción laboral (1-5)"]):
    sns.boxplot(x="renuncia", y=col, data=df, palette=["#4C9F70", "#D9534F"], ax=ax)
    ax.set_xticklabels(["Se queda (0)", "Renuncia (1)"])
    ax.set_title(f"{titulo} según renuncia")
    ax.set_xlabel("")
fig.suptitle("Boxplots por variable objetivo", fontsize=14)
guardar_figura("03_boxplots_salario_satisfaccion.png")

print(df.groupby("renuncia")[["salario_mensual", "satisfaccion_laboral"]].agg(["mean", "median"]).round(2))

# %% [markdown]
# **Patrones observados
# - Quienes renuncian tienen una satisfacción laboral claramente menor (mediana más baja).
# - El salario absoluto se diferencia poco entre grupos: lo que influye no es cuánto gana
#   en términos absolutos, sino si gana *menos de lo justo para su puesto*. Un gerente bien
#   pagado y un junior bien pagado ganan montos muy distintos, por eso la variable pierde
#   fuerza al compararla de forma cruda.

# # 3. MODELADO (3 algoritmos)

# %%
# ============================================================
# 3.1 SEPARAR X / y Y DIVIDIR 80% TRAIN - 20% TEST (random_state=42)
# ============================================================
X = df.drop(columns="renuncia")
y = df["renuncia"]

# stratify=y mantiene la misma proporción de clases (≈78/22) en train y en test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"% renuncia en train: {y_train.mean():.1%}  |  en test: {y_test.mean():.1%}")

# ============================================================
# 3.2 ESTANDARIZACIÓN  ← AQUÍ SE APLICA StandardScaler
#     fit SOLO con TRAIN; el test solo se transforma (evita data leakage)
# ============================================================
scaler = StandardScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)  # fit + transform en TRAIN
X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)         # solo transform en TEST
print("Media de train escalado (≈0):", X_train_sc.mean().round(3).abs().max())
print("Std de train escalado   (≈1):", X_train_sc.std(ddof=0).round(3).unique())


# ============================================================
# 3.3 DEFINICIÓN DE MODELOS Y ENTRENAMIENTO
# ============================================================
modelos = {
    "Regresión Logística": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            random_state=SEED, n_jobs=N_JOBS),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),   # sklearn (sin XGBoost)
}

# GradientBoosting de sklearn no tiene class_weight -> usamos sample_weight balanceado
peso_train = compute_sample_weight("balanced", y_train)


def entrenar(nombre, modelo, X_tr, y_tr, pesos=None):
    """Entrena un modelo; Gradient Boosting recibe pesos de muestra."""
    if nombre == "Gradient Boosting":
        modelo.fit(X_tr, y_tr, sample_weight=pesos)
    else:
        modelo.fit(X_tr, y_tr)
    return modelo


def calcular_metricas(y_real, y_pred, y_proba):
    return {
        "Accuracy": accuracy_score(y_real, y_pred),
        "Precisión": precision_score(y_real, y_pred, zero_division=0),
        "Recall": recall_score(y_real, y_pred, zero_division=0),
        "F1-Score": f1_score(y_real, y_pred, zero_division=0),
        "AUC-ROC": roc_auc_score(y_real, y_proba),
    }


resultados, predicciones = {}, {}
for nombre, modelo in modelos.items():
    entrenar(nombre, modelo, X_train_sc, y_train, peso_train)
    y_pred = modelo.predict(X_test_sc)
    y_proba = modelo.predict_proba(X_test_sc)[:, 1]
    resultados[nombre] = calcular_metricas(y_test, y_pred, y_proba)
    predicciones[nombre] = (y_pred, y_proba)

tabla_metricas = pd.DataFrame(resultados).T.round(4)
tabla_metricas.to_csv(BASE / "metricas_modelos_base.csv", encoding="utf-8-sig")
print("MÉTRICAS EN EL CONJUNTO DE PRUEBA (modelos base)")
print(tabla_metricas)

# Referencia: un "modelo tonto" que SIEMPRE predice "se queda"
dummy = DummyClassifier(strategy="most_frequent").fit(X_train_sc, y_train)
acc_dummy = accuracy_score(y_test, dummy.predict(X_test_sc))
print(f"\nModelo tonto (siempre predice 'se queda'): Accuracy = {acc_dummy:.1%}, "
      f"Recall = 0.0%  → por eso el Accuracy engaña.")

# %%
# ============================================================
# 3.4 CURVA ROC DE LOS 3 MODELOS EN UNA SOLA FIGURA
# ============================================================
plt.figure(figsize=(7.5, 6))
colores = {"Regresión Logística": "#1f77b4", "Random Forest": "#2ca02c", "Gradient Boosting": "#d62728"}
for nombre, (_, proba) in predicciones.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, lw=2.2, color=colores[nombre],
             label=f"{nombre} (AUC = {resultados[nombre]['AUC-ROC']:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Azar (AUC = 0.500)")
plt.xlabel("Tasa de falsos positivos (FPR)")
plt.ylabel("Tasa de verdaderos positivos (TPR = Recall)")
plt.title("Curvas ROC – comparación de modelos (conjunto de prueba)")
plt.legend(loc="lower right")
guardar_figura("04_curvas_roc_modelos.png")

# %%
# ============================================================
# 3.5 MATRIZ DE CONFUSIÓN DE CADA MODELO
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, (nombre, (y_pred, _)) in zip(axes, predicciones.items()):
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Se queda", "Renuncia"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(nombre)
    ax.grid(False)
fig.suptitle("Matrices de confusión (conjunto de prueba)", fontsize=14)
guardar_figura("05_matrices_confusion.png")

# %%
# ============================================================
# 3.6 FEATURE IMPORTANCE (Random Forest y Gradient Boosting)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
for ax, nombre, color in zip(axes, ["Random Forest", "Gradient Boosting"], ["#2ca02c", "#d62728"]):
    imp = pd.Series(modelos[nombre].feature_importances_, index=X.columns).sort_values()
    imp.plot(kind="barh", ax=ax, color=color)
    ax.set_title(f"Importancia de variables – {nombre}")
    ax.set_xlabel("Importancia")
guardar_figura("06_feature_importance.png")

imp_rf = pd.Series(modelos["Random Forest"].feature_importances_, index=X.columns).sort_values(ascending=False)
imp_gb = pd.Series(modelos["Gradient Boosting"].feature_importances_, index=X.columns).sort_values(ascending=False)
print("Top 5 Random Forest:\n", imp_rf.head(5).round(3), "\n")
print("Top 5 Gradient Boosting:\n", imp_gb.head(5).round(3))

# %% [markdown]
# # 4. OPTIMIZACIÓN CON CROSS-VALIDATION

# %%
# ============================================================
# 4.1 ELEGIR EL MEJOR MODELO (mayor F1 en test; desempate por AUC)
# ============================================================
mejor_nombre = tabla_metricas.sort_values(["F1-Score", "AUC-ROC"], ascending=False).index[0]
print("Mejor modelo base:", mejor_nombre)
print(tabla_metricas.loc[mejor_nombre])

# %%
# ============================================================
# 4.2 K-FOLD CROSS-VALIDATION (k=5) DEL MEJOR MODELO
#     El StandardScaler se ajusta DENTRO de cada fold (Pipeline) -> sin fuga de datos
# ============================================================
def crear_pipeline(modelo):
    return Pipeline([("scaler", StandardScaler()), ("clf", clone(modelo))])


def f1_cross_val(nombre, modelo, X_data, y_data, k=5):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    scores = []
    for idx_tr, idx_va in skf.split(X_data, y_data):
        pipe = crear_pipeline(modelo)
        y_tr = y_data.iloc[idx_tr]
        if nombre == "Gradient Boosting":
            pipe.fit(X_data.iloc[idx_tr], y_tr, clf__sample_weight=compute_sample_weight("balanced", y_tr))
        else:
            pipe.fit(X_data.iloc[idx_tr], y_tr)
        scores.append(f1_score(y_data.iloc[idx_va], pipe.predict(X_data.iloc[idx_va])))
    return np.array(scores)


# Usamos solo el conjunto de ENTRENAMIENTO para que el test siga siendo "virgen"
cv_scores = f1_cross_val(mejor_nombre, modelos[mejor_nombre], X_train, y_train)
print(f"F1 por fold ({mejor_nombre}): {np.round(cv_scores, 4)}")
print(f"F1 medio = {cv_scores.mean():.4f}  |  Desviación estándar = {cv_scores.std():.4f}")

# Extra: CV de los otros modelos para respaldar la elección
cv_todos = {n: f1_cross_val(n, m, X_train, y_train) for n, m in modelos.items()}
tabla_cv = pd.DataFrame({n: {"F1 medio (CV)": s.mean(), "F1 std (CV)": s.std()} for n, s in cv_todos.items()}).T.round(4)
print("\nCross-validation (k=5) de los 3 modelos:")
print(tabla_cv)
tabla_cv.to_csv(BASE / "cross_validation_f1.csv", encoding="utf-8-sig")

# %%
# ============================================================
# 4.3 GRIDSEARCHCV (≥ 3 hiperparámetros) SOBRE EL MEJOR MODELO
# ============================================================
GRIDS = {
    "Regresión Logística": {
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__penalty": ["l1", "l2"],
        "clf__class_weight": [None, "balanced"],
        "clf__solver": ["liblinear"],
    },
    "Random Forest": {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [None, 6, 10, 15],
        "clf__min_samples_leaf": [1, 3, 5, 10],
        "clf__max_features": ["sqrt", 0.5],
    },
    "Gradient Boosting": {
        "clf__n_estimators": [100, 200, 300],
        "clf__learning_rate": [0.03, 0.05, 0.1],
        "clf__max_depth": [2, 3, 4],
        "clf__subsample": [0.7, 1.0],
    },
}
param_grid = GRIDS[mejor_nombre]
print("Hiperparámetros probados para", mejor_nombre)
for p, vals in param_grid.items():
    print(f"   {p.replace('clf__', ''):20s} {vals}")

grid = GridSearchCV(
    estimator=crear_pipeline(modelos[mejor_nombre]),
    param_grid=param_grid,
    scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
    n_jobs=N_JOBS,
    refit=True,
)
if mejor_nombre == "Gradient Boosting":
    grid.fit(X_train, y_train, clf__sample_weight=peso_train)
else:
    grid.fit(X_train, y_train)

print("\nMejor conjunto de hiperparámetros:")
for p, v in grid.best_params_.items():
    print(f"   {p.replace('clf__', ''):20s} {v}")
print(f"F1 medio en CV con el mejor conjunto: {grid.best_score_:.4f}")

# %%
# ============================================================
# 4.4 ¿QUÉ HIPERPARÁMETRO TUVO MÁS IMPACTO?
#     Para cada parámetro: promedio del F1(CV) por cada valor probado.
#     Mayor rango (máx - mín) = mayor impacto.
# ============================================================
res = pd.DataFrame(grid.cv_results_)
impacto = {}
for p in param_grid:
    if len(param_grid[p]) < 2:
        continue
    medias = res.groupby(res[f"param_{p}"].astype(str))["mean_test_score"].mean()
    impacto[p.replace("clf__", "")] = medias.max() - medias.min()
    print(f"\n{p.replace('clf__', '')}:")
    print(medias.round(4).to_string())
impacto = pd.Series(impacto).sort_values(ascending=False)
print("\nImpacto (rango del F1 medio por hiperparámetro):")
print(impacto.round(4))
print(f"→ Hiperparámetro más influyente: {impacto.index[0]}")

plt.figure(figsize=(7, 4))
impacto.sort_values().plot(kind="barh", color="#6f42c1")
plt.xlabel("Rango del F1 medio (CV)")
plt.title(f"Impacto de cada hiperparámetro – {mejor_nombre}")
guardar_figura("07_impacto_hiperparametros.png")

# %% [markdown]
# # 5. MODELO BASE vs MODELO OPTIMIZADO

# %%
# ============================================================
# 5.1 TABLA COMPARATIVA BASE vs OPTIMIZADO (conjunto de prueba)
# ============================================================
modelo_opt = grid.best_estimator_            # Pipeline ya entrenado (scaler + modelo)
y_pred_opt = modelo_opt.predict(X_test)
y_proba_opt = modelo_opt.predict_proba(X_test)[:, 1]
met_opt = calcular_metricas(y_test, y_pred_opt, y_proba_opt)

comparacion = pd.DataFrame({
    f"{mejor_nombre} (base)": resultados[mejor_nombre],
    f"{mejor_nombre} (optimizado)": met_opt,
}).T
comparacion = comparacion.round(4)
dif = (comparacion.iloc[1] - comparacion.iloc[0]).round(4)
print(comparacion)
print("\nDiferencia (optimizado − base):")
print(dif.to_string())
comparacion.to_csv(BASE / "comparacion_base_vs_optimizado.csv", encoding="utf-8-sig")

# Gráfico comparativo
ax = comparacion.T.plot(kind="bar", figsize=(9, 5), color=["#7f7f7f", "#1f77b4"], rot=0)
ax.set_ylim(0, 1.05)
ax.set_title("Modelo base vs modelo optimizado (conjunto de prueba)")
for cont in ax.containers:
    ax.bar_label(cont, fmt="%.2f", fontsize=8)
guardar_figura("08_comparacion_base_vs_optimizado.png")

# %%
# ============================================================
# 5.2 MATRIZ DE CONFUSIÓN Y ROC DEL MODELO FINAL (optimizado)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
cm_opt = confusion_matrix(y_test, y_pred_opt)
ConfusionMatrixDisplay(cm_opt, display_labels=["Se queda", "Renuncia"]).plot(
    ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
axes[0].set_title(f"Matriz de confusión – {mejor_nombre} optimizado")
axes[0].grid(False)

for nombre, (_, proba) in predicciones.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[1].plot(fpr, tpr, lw=1.5, alpha=0.6, label=f"{nombre} base ({resultados[nombre]['AUC-ROC']:.3f})")
fpr, tpr, _ = roc_curve(y_test, y_proba_opt)
axes[1].plot(fpr, tpr, lw=3, color="black", label=f"{mejor_nombre} OPTIMIZADO ({met_opt['AUC-ROC']:.3f})")
axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set_xlabel("FPR")
axes[1].set_ylabel("TPR")
axes[1].set_title("ROC: modelos base vs optimizado")
axes[1].legend(loc="lower right")
guardar_figura("09_confusion_y_roc_modelo_final.png")

tn, fp, fn, tp = cm_opt.ravel()
print(f"Verdaderos negativos (se queda, predijo se queda): {tn}")
print(f"Falsos positivos   (se queda, predijo renuncia)  : {fp}  → retención innecesaria")
print(f"Falsos negativos   (renuncia, predijo se queda)  : {fn}  → fuga de talento NO detectada")
print(f"Verdaderos positivos (renuncia, predijo renuncia): {tp}  → renuncias detectadas a tiempo")

# %%
# ============================================================
# 5.3 UMBRAL DE DECISIÓN: ¿Priorizar Recall? (costo de cada error)
# ============================================================
filas = []
for umbral in [0.2, 0.3, 0.4, 0.5, 0.6]:
    pred = (y_proba_opt >= umbral).astype(int)
    filas.append({"Umbral": umbral,
                  "Precisión": precision_score(y_test, pred, zero_division=0),
                  "Recall": recall_score(y_test, pred),
                  "F1": f1_score(y_test, pred),
                  "Empleados señalados": int(pred.sum())})
tabla_umbral = pd.DataFrame(filas).round(3)
print(tabla_umbral.to_string(index=False))
tabla_umbral.to_csv(BASE / "analisis_umbral.csv", index=False, encoding="utf-8-sig")

# %%
# ============================================================
# 6. RESUMEN FINAL
# ============================================================
print("=" * 70)
print("RESUMEN FINAL")
print("=" * 70)
print(f"Dataset: {len(df)} empleados | renuncia: {df.renuncia.mean():.1%}")
print(f"Top 3 correlaciones con renuncia: {', '.join(top3.index)}")
print("\nMétricas modelos base (test):")
print(tabla_metricas)
print(f"\nMejor modelo base: {mejor_nombre}")
print(f"F1 CV (k=5): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"Mejores hiperparámetros: { {k.replace('clf__', ''): v for k, v in grid.best_params_.items()} }")
print("\nBase vs optimizado:")
print(comparacion)
print(f"\nAccuracy del modelo tonto: {acc_dummy:.1%}")
print(f"\nGráficos guardados en: {CARPETA_GRAFICOS}")
for f in sorted(CARPETA_GRAFICOS.glob("*.png")):
    print("   -", f.name)
