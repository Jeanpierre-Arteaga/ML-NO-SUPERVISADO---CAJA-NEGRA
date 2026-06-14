# -*- coding: utf-8 -*-
"""
reduccion_core.py
=================
NÚCLEO METODOLÓGICO (sin interfaz) del proyecto de APRENDIZAJE NO SUPERVISADO
de CAJA NEGRA orientado a REDUCCIÓN DE DIMENSIONALIDAD.

Dos modelos de CAJA NEGRA:
  1) AUTOENCODER (red neuronal MLP que comprime y reconstruye los datos).
  2) UMAP (Uniform Manifold Approximation and Projection).

¿Por qué son "caja negra"? Porque su mapeo de entrada a salida no es
directamente interpretable: el autoencoder aprende pesos en capas ocultas y
UMAP construye una variedad no lineal; en ambos no puedes leer una regla
explícita (a diferencia de PCA, que es lineal e interpretable).

NOTA METODOLÓGICA
-----------------
Al no haber etiquetas:
  * NO aplican accuracy / precision / recall / F1.
  * Métricas apropiadas para reducción de dimensionalidad:
      - TRUSTWORTHINESS (∈[0,1], MAYOR mejor): mide cuán bien la proyección de
        baja dimensión preserva los vecinos locales del espacio original.
      - ERROR DE RECONSTRUCCIÓN (MSE, MENOR mejor): solo para el autoencoder,
        que sí reconstruye los datos.
  * La "validación cruzada" se adapta como ESTABILIDAD por submuestreo repetido
    (media ± desviación de las métricas).
  * El grid search es MANUAL (fuerza bruta): se recorren con bucles todas las
    combinaciones y se evalúan con esas métricas; no se usa GridSearchCV porque
    está pensado para problemas supervisados con etiquetas.
"""

from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.manifold import trustworthiness
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning

import umap  # umap-learn

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# CARGA Y PREPROCESAMIENTO (2.1)
# ---------------------------------------------------------------------------
def cargar_datos(ruta_csv: str) -> pd.DataFrame:
    """Carga un CSV y limpia nombres de columnas."""
    df = pd.read_csv(ruta_csv)
    df.columns = [str(c).strip() for c in df.columns]
    # El dataset de Kaggle suele traer columnas inútiles ('id', 'Unnamed: 32').
    for basura in ("id", "Id", "ID", "Unnamed: 32"):
        if basura in df.columns:
            df = df.drop(columns=[basura])
    return df


def identificar_columnas(df: pd.DataFrame):
    """Clasifica columnas y propone una etiqueta de referencia (NO se usa para
    entrenar; solo para colorear las proyecciones e interpretar)."""
    numericas = df.select_dtypes(include=[np.number]).columns.tolist()
    categoricas = df.select_dtypes(exclude=[np.number]).columns.tolist()
    candidatos = {"diagnosis", "target", "class", "label", "outcome", "y"}
    etiqueta = None
    for c in df.columns:
        if c.lower() in candidatos:
            etiqueta = c
            break
    if etiqueta is None:
        # primera columna de muy baja cardinalidad (binaria/categórica)
        for c in df.columns:
            if df[c].nunique(dropna=True) == 2:
                etiqueta = c
                break
    return {"numericas": numericas, "categoricas": categoricas,
            "etiqueta_sugerida": etiqueta}


def construir_preprocesador(num_cols, cat_cols) -> ColumnTransformer:
    """Imputa + ESCALA numéricas (z-score) y One-Hot para categóricas.

    El escalado es CRÍTICO: tanto el autoencoder como UMAP se basan en
    distancias/gradientes; sin escalar, las variables de mayor magnitud
    dominan. El preprocesador se ajusta SOLO con train (evita data leakage).
    """
    transformadores = []
    if num_cols:
        transformadores.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler())]), num_cols))
    if cat_cols:
        transformadores.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False))]), cat_cols))
    return ColumnTransformer(transformadores, remainder="drop")


def preparar_X(df, num_cols, cat_cols):
    return df[list(num_cols) + list(cat_cols)].copy()


# ---------------------------------------------------------------------------
# MODELO 1: AUTOENCODER (MLP que comprime y reconstruye)
# ---------------------------------------------------------------------------
def _activacion(nombre, z):
    """Activación de la capa oculta (igual que la usada por MLPRegressor)."""
    if nombre == "relu":
        return np.maximum(0, z)
    if nombre == "tanh":
        return np.tanh(z)
    if nombre == "logistic":
        return 1.0 / (1.0 + np.exp(-z))
    return z


def entrenar_autoencoder(X, params, random_state=42):
    """Entrena un autoencoder con arquitectura (h, cuello, h).

    Es un MLPRegressor cuyo OBJETIVO es reconstruir su propia entrada (y = X).
    La capa central ('cuello de botella') es la representación comprimida.
    """
    h = params.get("hidden", 16)
    cuello = params["n_components"]
    ae = MLPRegressor(
        hidden_layer_sizes=(h, cuello, h),
        activation=params.get("activation", "tanh"),
        alpha=params.get("alpha", 1e-3),
        max_iter=params.get("max_iter", 300),
        random_state=random_state)
    ae.fit(X, X)
    return ae


def codificar_autoencoder(ae, X):
    """Forward pass hasta el cuello de botella: devuelve la representación
    comprimida (la 'proyección' de baja dimensión del autoencoder)."""
    a = _activacion(ae.activation, np.asarray(X) @ ae.coefs_[0] + ae.intercepts_[0])
    a = _activacion(ae.activation, a @ ae.coefs_[1] + ae.intercepts_[1])
    return a


def reconstruir_autoencoder(ae, X):
    """Reconstrucción completa (entrada -> cuello -> salida)."""
    return ae.predict(X)


# ---------------------------------------------------------------------------
# MODELO 2: UMAP
# ---------------------------------------------------------------------------
def entrenar_umap(X, params, random_state=42):
    """Ajusta UMAP. A diferencia de t-SNE, UMAP SÍ permite proyectar datos
    nuevos con .transform(), lo que habilita la evaluación sobre el 20% de
    prueba de forma limpia."""
    um = umap.UMAP(
        n_neighbors=params.get("n_neighbors", 15),
        min_dist=params.get("min_dist", 0.1),
        n_components=params.get("n_components", 2),
        random_state=random_state, verbose=False)
    um.fit(X)
    return um


# ---------------------------------------------------------------------------
# MÉTRICAS
# ---------------------------------------------------------------------------
def _trust(X_alta, X_baja, n_neighbors=10):
    """Trustworthiness segura (n_neighbors válido para el tamaño de muestra).
    Mide cuántos vecinos cercanos en BAJA dimensión lo eran también en ALTA
    (penaliza 'intrusos'). Mayor es mejor."""
    n = len(X_alta)
    k = max(2, min(n_neighbors, (n - 1) // 2))
    return float(trustworthiness(X_alta, X_baja, n_neighbors=k))


def _continuity(X_alta, X_baja, n_neighbors=10):
    """Continuity: el dual de la trustworthiness. Mide cuántos vecinos cercanos
    en ALTA dimensión se conservan en BAJA (penaliza vecinos 'perdidos'). Se
    obtiene intercambiando los roles de los espacios en la trustworthiness.
    El profe la pide junto a la trustworthiness para UMAP. Mayor es mejor."""
    n = len(X_alta)
    k = max(2, min(n_neighbors, (n - 1) // 2))
    return float(trustworthiness(X_baja, X_alta, n_neighbors=k))


def metricas_modelo(modelo, objeto, X_alta, n_neighbors=10):
    """Calcula las métricas apropiadas según el modelo (alineadas con el PDF):
    - Ambos: TRUSTWORTHINESS y CONTINUITY sobre la proyección.
    - Autoencoder: además ERROR DE RECONSTRUCCIÓN (MSE y MAE).
    """
    if modelo == "autoencoder":
        emb = codificar_autoencoder(objeto, X_alta)
        rec = reconstruir_autoencoder(objeto, X_alta)
        return {"trustworthiness": _trust(X_alta, emb, n_neighbors),
                "continuity": _continuity(X_alta, emb, n_neighbors),
                "mse": float(mean_squared_error(X_alta, rec)),
                "mae": float(mean_absolute_error(X_alta, rec)),
                "embedding": emb}
    elif modelo == "umap":
        emb = objeto.transform(X_alta)
        return {"trustworthiness": _trust(X_alta, emb, n_neighbors),
                "continuity": _continuity(X_alta, emb, n_neighbors),
                "mse": np.nan, "mae": np.nan, "embedding": emb}
    raise ValueError(modelo)


# ---------------------------------------------------------------------------
# 2.2  VALIDACIÓN CRUZADA POR SUBMUESTREO (estabilidad)
# ---------------------------------------------------------------------------
def cv_estabilidad(modelo, params, X_train, n_repeticiones=4,
                   fraccion=0.8, random_state=42, n_neighbors=10):
    """Re-ajusta el modelo en submuestras aleatorias del 80% y reporta media y
    desviación de las métricas. Baja desviación = proyección estable."""
    rng = np.random.default_rng(random_state)
    X = np.asarray(X_train)
    n = X.shape[0]
    tam = max(int(round(fraccion * n)), 30)
    tw, cont, mse, mae = [], [], [], []
    for i in range(n_repeticiones):
        idx = rng.choice(n, size=tam, replace=False)
        Xs = X[idx]
        rs = int(rng.integers(0, 10_000))
        if modelo == "autoencoder":
            obj = entrenar_autoencoder(Xs, params, random_state=rs)
        else:
            obj = entrenar_umap(Xs, params, random_state=rs)
        m = metricas_modelo(modelo, obj, Xs, n_neighbors)
        tw.append(m["trustworthiness"]); cont.append(m["continuity"])
        if not np.isnan(m["mse"]):
            mse.append(m["mse"]); mae.append(m["mae"])
    res = {"trustworthiness_mean": float(np.mean(tw)),
           "trustworthiness_std": float(np.std(tw)),
           "continuity_mean": float(np.mean(cont)),
           "continuity_std": float(np.std(cont))}
    res["mse_mean"] = float(np.mean(mse)) if mse else np.nan
    res["mse_std"] = float(np.std(mse)) if mse else np.nan
    res["mae_mean"] = float(np.mean(mae)) if mae else np.nan
    return res


# ---------------------------------------------------------------------------
# OPTIMIZACIÓN: GRID SEARCH MANUAL (fuerza bruta)
# ---------------------------------------------------------------------------
def _combos_autoencoder():
    """Combinaciones del autoencoder. Se fija n_components=2 para que la
    proyección sea comparable con UMAP (también 2D) y directamente graficable;
    se optimizan tamaño de capa, activación y regularización (alpha). La
    elección de la dimensión latente se justifica aparte con la curva de
    dimensión latente."""
    combos = []
    for h in (16, 32):
        for act in ("tanh", "relu"):
            for alpha in (1e-3, 1e-2):
                combos.append({"n_components": 2, "hidden": h,
                               "activation": act, "alpha": alpha,
                               "max_iter": 300})
    return combos


def _combos_umap():
    combos = []
    for nn in (5, 15, 30):
        for md in (0.1, 0.5):
            combos.append({"n_neighbors": nn, "min_dist": md,
                           "n_components": 2})
    return combos


def grid_search_manual(modelo, X_train, n_repeticiones=4, random_state=42,
                       n_neighbors=10):
    """GRID SEARCH MANUAL: recorre todas las combinaciones y elige la mejor por
    TRUSTWORTHINESS media (desempate: menor desviación). No usa GridSearchCV
    porque éste puntúa contra etiquetas (paradigma supervisado)."""
    combos = (_combos_autoencoder() if modelo == "autoencoder"
              else _combos_umap())
    resultados = []
    for params in combos:
        cv = cv_estabilidad(modelo, params, X_train,
                            n_repeticiones=n_repeticiones,
                            random_state=random_state, n_neighbors=n_neighbors)
        fila = dict(params); fila.update(cv)
        resultados.append(fila)

    def clave(f):
        tw = f.get("trustworthiness_mean", np.nan)
        sd = f.get("trustworthiness_std", np.nan)
        tw = -np.inf if (tw is None or np.isnan(tw)) else tw
        sd = np.inf if (sd is None or np.isnan(sd)) else sd
        return (tw, -sd)

    resultados.sort(key=clave, reverse=True)
    return resultados, resultados[0]


# ---------------------------------------------------------------------------
# 2.3  ENTRENAMIENTO FINAL Y EVALUACIÓN EN EL 20% DE PRUEBA
# ---------------------------------------------------------------------------
def entrenar_final(modelo, X_train, best_params, random_state=42):
    if modelo == "autoencoder":
        return entrenar_autoencoder(X_train, best_params, random_state)
    return entrenar_umap(X_train, best_params, random_state)


def evaluar_test(modelo, objeto, X_test, n_neighbors=10):
    """Proyecta el 20% de prueba con el modelo entrenado y calcula métricas."""
    return metricas_modelo(modelo, objeto, np.asarray(X_test), n_neighbors)


# ---------------------------------------------------------------------------
# CURVA DE DIMENSIÓN LATENTE (análogo al "método del codo" para AE)
# ---------------------------------------------------------------------------
def curva_dimension_latente(X_train, dims=(2, 3, 5, 8, 10), random_state=42,
                            n_neighbors=10):
    """Para el autoencoder: trustworthiness y MSE de reconstrucción según el
    tamaño del cuello de botella. Ayuda a justificar la dimensión latente:
    se busca el punto donde aumentar dimensiones ya casi no mejora."""
    X = np.asarray(X_train)
    ds, tw, mse = [], [], []
    for d in dims:
        ae = entrenar_autoencoder(X, {"n_components": d, "hidden": 32,
                                      "activation": "tanh", "max_iter": 400},
                                  random_state=random_state)
        m = metricas_modelo("autoencoder", ae, X, n_neighbors)
        ds.append(d); tw.append(m["trustworthiness"]); mse.append(m["mse"])
    return ds, tw, mse


# ---------------------------------------------------------------------------
# UTILIDAD: proyección 2D para graficar (toma las 2 primeras dimensiones)
# ---------------------------------------------------------------------------
def a_2d(embedding):
    emb = np.asarray(embedding)
    if emb.shape[1] >= 2:
        return emb[:, :2]
    # si el cuello fuese 1D, duplica para poder graficar
    return np.column_stack([emb[:, 0], np.zeros(len(emb))])


# ---------------------------------------------------------------------------
# CONTEXTO DE LA PROYECCIÓN (NO es una predicción de clase)
# ---------------------------------------------------------------------------
def region_referencia_cercana(emb_train_2d, ref_train, punto_2d, k=15):
    """Devuelve, como CONTEXTO, la clase de referencia predominante entre los k
    vecinos más cercanos del punto proyectado dentro del mapa de entrenamiento,
    junto con su proporción.

    IMPORTANTE: esto NO es una predicción del modelo de reducción (que solo
    proyecta, no clasifica). Es una lectura del mapa usando la etiqueta de
    referencia, útil para interpretar en qué zona cayó la muestra.
    """
    if ref_train is None:
        return None, None
    emb = np.asarray(emb_train_2d)
    ref = np.asarray(ref_train)
    d = np.sqrt(((emb - np.asarray(punto_2d)) ** 2).sum(axis=1))
    vecinos = ref[np.argsort(d)[:max(1, min(k, len(d)))]]
    valores, cuentas = np.unique(vecinos, return_counts=True)
    i = int(np.argmax(cuentas))
    return valores[i], float(cuentas[i] / cuentas.sum())


# ---------------------------------------------------------------------------
# PERFIL POR CLASE DE REFERENCIA (para interpretar las visualizaciones)
# ---------------------------------------------------------------------------
def perfil_por_clase(df_features_originales: pd.DataFrame, ref_labels):
    """Tabla con la MEDIA de cada variable original agrupada por la etiqueta de
    referencia. No es un 'perfil de clúster' (aquí no se agrupa), sino una
    descripción de las clases conocidas para interpretar qué separa el mapa 2D.
    """
    if ref_labels is None:
        return None
    df = df_features_originales.select_dtypes(include=[np.number]).copy()
    df["__clase__"] = np.asarray(ref_labels)
    perfil = df.groupby("__clase__").mean(numeric_only=True)
    perfil["n_muestras"] = df.groupby("__clase__").size()
    perfil.index.name = "clase"
    return perfil


# ---------------------------------------------------------------------------
# EDA: CORRELACIONES, VARIANZA PCA (SCREE PLOT) Y RADAR POR CLASE
# ---------------------------------------------------------------------------
def matriz_correlacion(df: pd.DataFrame, num_cols):
    """Matriz de correlaciones de Pearson de las variables numéricas."""
    return df[list(num_cols)].corr()


def varianza_pca(X_train, n_componentes=10):
    """Varianza explicada por cada componente principal (scree plot) y varianza
    acumulada. Justifica CUÁNTAS dimensiones se necesitan para conservar la
    información: es el análogo lineal e interpretable de lo que hacen el
    autoencoder y UMAP, y motiva la reducción a pocas dimensiones."""
    X = np.asarray(X_train)
    n = int(min(n_componentes, X.shape[1]))
    pca = PCA(n_components=n).fit(X)
    ratio = pca.explained_variance_ratio_
    return list(range(1, n + 1)), ratio.tolist(), np.cumsum(ratio).tolist()


def radar_por_clase(perfil_clase_df: pd.DataFrame):
    """Normaliza (min-max entre clases) las medias de cada variable para un
    radar comparativo de las clases de referencia. Devuelve (variables, dict
    clase -> valores 0-1)."""
    feats = [c for c in perfil_clase_df.columns if c != "n_muestras"]
    sub = perfil_clase_df[feats]
    mn = sub.min(axis=0)
    rng = (sub.max(axis=0) - sub.min(axis=0)).replace(0, 1.0)
    norm = (sub - mn) / rng
    return feats, {cl: norm.loc[cl].values.tolist() for cl in norm.index}