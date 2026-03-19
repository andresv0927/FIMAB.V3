# ================================================================
#  DENGUE FLORIDABLANCA 2023
#  COMPARACIÓN COMPLETA DE MODELOS
#  ─────────────────────────────────────────────────────────────
#  MODELOS INCLUIDOS:
#    1. Fourier + Mínimos Cuadrados (baseline original)
#    2. Random Forest Regressor
#    3. Gradient Boosting (sklearn)
#    4. Support Vector Regression (SVR)
#    5. XGBoost (si está instalado)
#    6. LSTM — Deep Learning (TensorFlow/Keras)
#    7. Ensemble (promedio ponderado por R²)
#  ─────────────────────────────────────────────────────────────
#  INGENIERÍA DE CARACTERÍSTICAS (52 puntos → features ricos):
#    • Componentes de Fourier
#    • Lags temporales (t-1, t-2, t-4, t-8)
#    • Rolling mean / rolling std
#    • Tendencia lineal y cuadrática
#    • Semana normalizada
#  ─────────────────────────────────────────────────────────────
#  INSTALACIÓN (si falta algún paquete):
#    pip install numpy pandas matplotlib scikit-learn tensorflow xgboost
# ================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import cross_val_score, KFold

# ── TensorFlow / Keras (opcional pero incluido) ──────────────────
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    tf.get_logger().setLevel('ERROR')
    TF_OK = True
except ImportError:
    TF_OK = False
    print("⚠️  TensorFlow no instalado — LSTM omitido. Instalar: pip install tensorflow")

# ── XGBoost (opcional) ────────────────────────────────────────────
try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False
    print("⚠️  XGBoost no instalado — omitido. Instalar: pip install xgboost")

# ══════════════════════════════════════════════════════════════════
#  DATOS REALES — FLORIDABLANCA 2023
# ══════════════════════════════════════════════════════════════════
SEMANAS = np.arange(1, 53, dtype=float)
CASOS   = np.array([
    4,  7,  8,  2,  8,  7,  1,  1,  9,  8,
    3,  6, 10, 11, 11,  9,  5, 21, 23, 25,
   18, 30, 16, 16, 26, 24, 18, 23, 39, 30,
   30, 42, 42, 55, 49, 72, 53, 60, 43, 69,
   56, 58, 67, 43, 52, 46, 54, 52, 54, 50,
   64, 56
], dtype=float)

T = 52.0   # periodo estacional


# ══════════════════════════════════════════════════════════════════
#  1. INGENIERÍA DE CARACTERÍSTICAS
# ══════════════════════════════════════════════════════════════════
def construir_features(semanas: np.ndarray, casos: np.ndarray = None,
                       N_fourier: int = 6) -> pd.DataFrame:
    """
    Construye un DataFrame de features para cualquier array de semanas.

    Features generadas
    ------------------
    • Tendencia lineal y cuadrática (semana normalizada)
    • N_fourier pares de Fourier  cos/sin(2πns/52)
    • Lags de casos:   lag_1, lag_2, lag_4, lag_8
      (solo cuando 'casos' está disponible)
    • Rolling mean y rolling std ventana 4 semanas
      (solo cuando 'casos' está disponible)
    """
    df = pd.DataFrame({'semana': semanas})

    # ─ Tendencia ─────────────────────────────────────────────────
    s_norm = (semanas - 1.0) / (T - 1.0)           # [0, 1]
    df['s_lin']  = s_norm
    df['s_quad'] = s_norm ** 2

    # ─ Fourier ───────────────────────────────────────────────────
    for n in range(1, N_fourier + 1):
        w = 2 * np.pi * n / T
        df[f'cos_{n}'] = np.cos(w * semanas)
        df[f'sin_{n}'] = np.sin(w * semanas)

    # ─ Lags y rolling (requieren serie de casos) ─────────────────
    if casos is not None:
        serie = pd.Series(casos, index=semanas.astype(int))
        for lag in [1, 2, 4, 8]:
            df[f'lag_{lag}'] = serie.shift(lag).values
        df['roll_mean_4'] = serie.rolling(4, min_periods=1).mean().values
        df['roll_std_4']  = serie.rolling(4, min_periods=1).std(ddof=0).values.clip(0)

    return df


def preparar_train(semanas, casos, N_fourier=6):
    """Retorna X (array) e y (array) listos para entrenar, con NaN eliminados."""
    df = construir_features(semanas, casos, N_fourier)
    y  = casos.copy()
    mask = df.notna().all(axis=1)          # elimina filas con NaN (por lags)
    return df[mask].values, y[mask], mask


# ══════════════════════════════════════════════════════════════════
#  2. MODELO BASELINE — FOURIER + MÍNIMOS CUADRADOS
# ══════════════════════════════════════════════════════════════════
def matriz_fourier(s, N=20, T_=52.0):
    cols = [np.ones_like(s), s]
    for n in range(1, N + 1):
        w = 2 * np.pi * n / T_
        cols += [np.cos(w * s), np.sin(w * s)]
    return np.column_stack(cols)


def ajustar_fourier(s, y, N=20):
    Phi = matriz_fourier(s, N)
    th, _, rank, _ = np.linalg.lstsq(Phi, y, rcond=None)
    yp = Phi @ th
    return th, yp, {'r2': r2_score(y, yp),
                    'rmse': np.sqrt(mean_squared_error(y, yp)),
                    'mae': mean_absolute_error(y, yp),
                    'nombre': 'Fourier N=20 (MCO)'}


def evaluar_fourier(th, semanas, N=20):
    return np.maximum(matriz_fourier(semanas, N) @ th, 0)


# ══════════════════════════════════════════════════════════════════
#  3. MODELOS SKLEARN (Random Forest / GBM / SVR / XGBoost)
# ══════════════════════════════════════════════════════════════════
def entrenar_sklearn(X_train, y_train):
    """
    Entrena cuatro modelos con validación cruzada y retorna diccionario
    {nombre: {'modelo', 'cv_r2', 'cv_std'}}.
    """
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    modelos = {
        'Random Forest': RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            min_samples_leaf=2,
            random_state=42
        ),
        'SVR': SVR(
            kernel='rbf',
            C=100,
            epsilon=3,
            gamma='scale'
        ),
    }

    if XGB_OK:
        modelos['XGBoost'] = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0
        )

    resultados = {}
    for nombre, modelo in modelos.items():
        scores = cross_val_score(modelo, X_train, y_train,
                                 cv=kf, scoring='r2')
        modelo.fit(X_train, y_train)
        resultados[nombre] = {
            'modelo': modelo,
            'cv_r2': scores.mean(),
            'cv_std': scores.std()
        }
    return resultados


def predecir_sklearn(modelo, semanas_new, semanas_train, casos_train, N_fourier=6):
    """
    Genera predicciones para semanas nuevas usando el modelo entrenado.
    Los lags se calculan encadenando predicciones previas cuando
    la semana objetivo no está en el set de entrenamiento.
    """
    # Para semanas dentro del entrenamiento, usamos features exactas
    df_train = construir_features(semanas_train, casos_train, N_fourier)
    mask     = df_train.notna().all(axis=1)
    X_tr     = df_train[mask].values
    s_tr     = semanas_train[mask]

    preds = {}
    for s in semanas_train[mask]:
        idx = np.where(s_tr == s)[0][0]
        preds[int(s)] = float(modelo.predict(X_tr[idx:idx+1])[0])

    # Para semanas futuras, encadenamos
    max_s_train = int(semanas_train.max())
    historial   = dict(zip(semanas_train.astype(int), casos_train))
    historial.update(preds)

    def get_lag(semana, lag):
        s_lag = semana - lag
        return historial.get(int(s_lag), 0.0)

    for s in semanas_new:
        si = int(s)
        if si in preds:
            continue
        s_norm = (s - 1.0) / (T - 1.0)
        row = [s, s_norm, s_norm**2]   # semana + tendencia (igual que construir_features)
        for n in range(1, N_fourier + 1):
            w = 2 * np.pi * n / T
            row += [np.cos(w * s), np.sin(w * s)]
        for lag in [1, 2, 4, 8]:
            row.append(get_lag(si, lag))
        # rolling mean / std de las últimas 4 semanas del historial
        ultimas = [historial.get(si - k, 0.0) for k in range(1, 5)]
        row.append(np.mean(ultimas))
        row.append(float(np.std(ultimas, ddof=0)))

        pred = max(0.0, float(modelo.predict(np.array([row]))[0]))
        preds[si] = pred
        historial[si] = pred

    return np.array([max(0.0, preds.get(int(s), 0.0)) for s in semanas_new])


# ══════════════════════════════════════════════════════════════════
#  4. MODELO LSTM — DEEP LEARNING
# ══════════════════════════════════════════════════════════════════
def construir_lstm(lookback: int = 8):
    """
    Red LSTM Bidireccional para series temporales cortas.
    Arquitectura:  Bidir-LSTM(64) → Dropout → LSTM(32) → Dense(16) → Dense(1)
    """
    model = Sequential([
        Bidirectional(LSTM(64, return_sequences=True,
                           input_shape=(lookback, 1))),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model


def entrenar_lstm(casos: np.ndarray, lookback: int = 8, epochs: int = 500):
    """
    Prepara ventanas deslizantes y entrena el modelo LSTM.
    Retorna el modelo, el scaler y las predicciones en muestra.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    datos_sc = scaler.fit_transform(casos.reshape(-1, 1))

    # Construir ventanas  [t-lookback .. t-1] → t
    X_seq, y_seq = [], []
    for i in range(lookback, len(datos_sc)):
        X_seq.append(datos_sc[i - lookback:i, 0])
        y_seq.append(datos_sc[i, 0])
    X_seq = np.array(X_seq).reshape(-1, lookback, 1)
    y_seq = np.array(y_seq)

    model = construir_lstm(lookback)
    cb = [
        EarlyStopping(patience=40, restore_best_weights=True, monitor='loss'),
        ReduceLROnPlateau(patience=20, factor=0.5, monitor='loss', verbose=0)
    ]
    hist = model.fit(X_seq, y_seq, epochs=epochs, batch_size=8,
                     verbose=0, callbacks=cb)

    # Predicciones en muestra (a partir de semana lookback+1)
    y_pred_sc = model.predict(X_seq, verbose=0)
    y_pred    = scaler.inverse_transform(y_pred_sc).flatten()
    y_pred    = np.maximum(y_pred, 0)

    return model, scaler, y_pred, hist.history['loss']


def predecir_lstm(model, scaler, casos_hist: np.ndarray,
                  semanas_pred: np.ndarray, lookback: int = 8):
    """
    Genera predicciones futuras con LSTM encadenando salidas.
    """
    datos_sc  = scaler.transform(casos_hist.reshape(-1, 1)).flatten()
    ventana   = list(datos_sc[-lookback:])
    predichos = []

    for _ in semanas_pred:
        x_in = np.array(ventana[-lookback:]).reshape(1, lookback, 1)
        p_sc = model.predict(x_in, verbose=0)[0, 0]
        p    = max(0.0, float(scaler.inverse_transform([[p_sc]])[0, 0]))
        predichos.append(p)
        ventana.append(p_sc)

    return np.array(predichos)


# ══════════════════════════════════════════════════════════════════
#  5. ENSEMBLE (promedio ponderado por R²)
# ══════════════════════════════════════════════════════════════════
def ensemble_ponderado(predicciones: dict, metricas: dict):
    """
    Promedio ponderado de modelos usando su R² como peso.
    predicciones : {nombre: array}
    metricas     : {nombre: dict con 'r2'}
    """
    pesos_raw = {k: max(0.0, metricas[k]['r2']) for k in predicciones}
    total = sum(pesos_raw.values())
    if total == 0:
        pesos = {k: 1 / len(predicciones) for k in predicciones}
    else:
        pesos = {k: v / total for k, v in pesos_raw.items()}

    resultado = np.zeros(len(next(iter(predicciones.values()))))
    for nombre, pred in predicciones.items():
        resultado += pesos[nombre] * pred

    return np.maximum(resultado, 0), pesos


# ══════════════════════════════════════════════════════════════════
#  6. MÉTRICAS UNIFICADAS
# ══════════════════════════════════════════════════════════════════
def calcular_metricas(y_real, y_pred, nombre='Modelo'):
    return {
        'nombre': nombre,
        'r2'    : r2_score(y_real, y_pred),
        'rmse'  : np.sqrt(mean_squared_error(y_real, y_pred)),
        'mae'   : mean_absolute_error(y_real, y_pred)
    }


def imprimir_tabla_comparacion(tabla: list):
    sep = "═" * 70
    print("\n" + sep)
    print("  COMPARACIÓN DE MODELOS — DENGUE FLORIDABLANCA 2023")
    print(sep)
    print(f"  {'Modelo':<35} {'R²':>8}  {'RMSE':>7}  {'MAE':>7}  {'Tipo'}")
    print("  " + "─" * 66)
    for m in sorted(tabla, key=lambda x: -x['r2']):
        print(f"  {m['nombre']:<35} {m['r2']:>8.4f}  "
              f"{m['rmse']:>7.3f}  {m['mae']:>7.3f}  {m.get('tipo','─')}")
    print(sep + "\n")


# ══════════════════════════════════════════════════════════════════
#  7. VISUALIZACIÓN COMPLETA
# ══════════════════════════════════════════════════════════════════
def graficas_completas(semanas, casos,
                       resultados_semana,   # {nombre: array 52}
                       resultados_futuro,   # {nombre: array semanas 53-70}
                       metricas,            # {nombre: dict}
                       loss_lstm=None):

    xf   = np.linspace(1, 52, 800)
    xpro = np.arange(53, 71)

    colores = {
        'Fourier N=20 (MCO)'  : '#4ECDC4',
        'Random Forest'       : '#FFE66D',
        'Gradient Boosting'   : '#FF6B6B',
        'SVR'                 : '#C3B1E1',
        'XGBoost'             : '#F9A825',
        'LSTM Bidireccional'  : '#F48FB1',
        'Ensemble'            : '#FFFFFF',
    }

    fig = plt.figure(figsize=(24, 36), facecolor='#0f1117')
    fig.suptitle(
        'DENGUE FLORIDABLANCA 2023 — COMPARACIÓN COMPLETA ML + MCO\n'
        'Random Forest · Gradient Boosting · SVR · LSTM · Ensemble · Fourier MCO',
        fontsize=16, fontweight='bold', color='white', y=0.997
    )
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.50, wspace=0.30)

    def ax_style(ax, title='', xlabel='Semana', ylabel='Casos'):
        ax.set_facecolor('#1a1d27')
        [sp.set_color('#444') for sp in ax.spines.values()]
        ax.tick_params(colors='white', labelsize=9)
        ax.grid(alpha=0.15, color='#555')
        if title:
            ax.set_title(title, color='white', fontsize=11, pad=10)
        ax.set_xlabel(xlabel, color='#aaa', fontsize=10)
        ax.set_ylabel(ylabel, color='#aaa', fontsize=10)

    # ── G1: Todos los modelos en muestra ─────────────────────────
    ax = fig.add_subplot(gs[0, :])
    ax_style(ax, 'Ajuste en muestra — Todos los modelos vs. datos reales')
    ax.scatter(semanas, casos, color='white', s=80, zorder=10,
               label='Datos reales 2023', edgecolors='#aaa', lw=0.7)
    ax.plot(semanas, casos, color='white', lw=0.5, alpha=0.2)

    for nombre, pred in resultados_semana.items():
        s_idx = semanas[:len(pred)]
        ax.plot(s_idx, pred,
                color=colores.get(nombre, '#aaa'),
                lw=2.2 if nombre == 'Ensemble' else 1.8,
                ls='-',
                alpha=0.95 if nombre == 'Ensemble' else 0.80,
                zorder=9 if nombre == 'Ensemble' else 7,
                label=f"{nombre}  R²={metricas[nombre]['r2']:.4f}")

    ax.legend(facecolor='#252836', labelcolor='white', fontsize=9,
              ncol=2, loc='upper left')

    # ── G2: Fourier vs Gradient Boosting ─────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    ax_style(ax, 'Fourier MCO  vs  Gradient Boosting')
    ax.scatter(semanas, casos, color='white', s=55, zorder=8,
               edgecolors='#aaa', lw=0.5, label='Datos reales')
    for nombre in ['Fourier N=20 (MCO)', 'Gradient Boosting']:
        if nombre in resultados_semana:
            p = resultados_semana[nombre]
            ax.plot(semanas[:len(p)], p,
                    color=colores[nombre], lw=2.2,
                    label=f"{nombre}  R²={metricas[nombre]['r2']:.4f}")
    ax.legend(facecolor='#252836', labelcolor='white', fontsize=8)

    # ── G3: LSTM vs Ensemble ──────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    ax_style(ax, 'LSTM Bidireccional  vs  Ensemble')
    ax.scatter(semanas, casos, color='white', s=55, zorder=8,
               edgecolors='#aaa', lw=0.5, label='Datos reales')
    for nombre in ['LSTM Bidireccional', 'Ensemble']:
        if nombre in resultados_semana:
            p = resultados_semana[nombre]
            ax.plot(semanas[:len(p)], p,
                    color=colores[nombre], lw=2.2,
                    label=f"{nombre}  R²={metricas[nombre]['r2']:.4f}")
    ax.legend(facecolor='#252836', labelcolor='white', fontsize=8)

    # ── G4: Proyección semanas 53–70 ─────────────────────────────
    ax = fig.add_subplot(gs[2, :])
    ax_style(ax, 'Proyección semanas 53–70 — Todos los modelos')
    ax.scatter(semanas, casos, color='white', s=65, zorder=10,
               edgecolors='#aaa', lw=0.7, label='Datos reales 2023')
    ax.plot(semanas, casos, color='white', lw=0.5, alpha=0.15)
    ax.axvline(52, color='#888', ls='--', lw=1.5, alpha=0.7)
    ax.text(52.5, casos.max() * 1.05, 'Proyección →',
            color='#888', fontsize=9)

    for nombre, pred in resultados_futuro.items():
        ax.plot(xpro[:len(pred)], pred,
                color=colores.get(nombre, '#aaa'),
                lw=2.5 if nombre == 'Ensemble' else 1.8,
                ls='-',
                alpha=0.95 if nombre == 'Ensemble' else 0.75,
                label=f"{nombre}")
    ax.legend(facecolor='#252836', labelcolor='white', fontsize=9,
              ncol=3, loc='upper left')
    ax.set_xlim(1, 72)

    # ── G5: Real vs Predicho (scatter) ───────────────────────────
    ax = fig.add_subplot(gs[3, 0])
    ax_style(ax, 'Real vs Predicho (cada modelo)', 'Casos Reales', 'Casos Predichos')
    lim = casos.max() * 1.1
    ax.plot([0, lim], [0, lim], color='white', lw=1.5,
            ls='--', alpha=0.5, label='Línea perfecta')
    for nombre, pred in resultados_semana.items():
        n = min(len(pred), len(casos))
        ax.scatter(casos[:n], pred[:n],
                   color=colores.get(nombre, '#aaa'),
                   s=40, alpha=0.75, label=nombre)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.legend(facecolor='#252836', labelcolor='white', fontsize=7)

    # ── G6: Curva de pérdida LSTM ─────────────────────────────────
    ax = fig.add_subplot(gs[3, 1])
    ax_style(ax, 'Curva de pérdida — Entrenamiento LSTM',
             'Época', 'MSE Loss')
    if loss_lstm is not None:
        ax.plot(loss_lstm, color='#F48FB1', lw=2, label='Train Loss LSTM')
        ax.legend(facecolor='#252836', labelcolor='white', fontsize=9)
        ax.set_yscale('log')
    else:
        ax.text(0.5, 0.5, 'LSTM no disponible\n(instalar tensorflow)',
                transform=ax.transAxes, ha='center', va='center',
                color='#aaa', fontsize=12)

    plt.savefig('dengue_ml_completo.png', dpi=180, bbox_inches='tight',
                facecolor='#0f1117', edgecolor='none')
    plt.close()
    print("📊  dengue_ml_completo.png  guardada\n")


# ══════════════════════════════════════════════════════════════════
#  8. REPORTE TEXTO
# ══════════════════════════════════════════════════════════════════
def guardar_reporte_ml(metricas, pesos_ensemble, resultados_futuro):
    sep = "=" * 72
    lineas = [
        sep,
        "  REPORTE ML — DENGUE FLORIDABLANCA 2023",
        "  Semillero de Investigación en Epidemiología",
        sep, "",
        "MODELOS EVALUADOS",
        "─" * 50,
    ]
    for m in sorted(metricas.values(), key=lambda x: -x['r2']):
        lineas.append(
            f"  {m['nombre']:<35}  R²={m['r2']:.6f}  "
            f"RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}"
        )

    lineas += ["", "PESOS DEL ENSEMBLE", "─" * 50]
    for nombre, peso in sorted(pesos_ensemble.items(), key=lambda x: -x[1]):
        lineas.append(f"  {nombre:<35}  peso={peso:.4f}  ({peso*100:.1f}%)")

    lineas += ["", "PROYECCIONES FUTURAS (semanas 53–70)", "─" * 50,
               f"  {'Sem':>4}  " +
               "  ".join(f"{n[:12]:>12}" for n in resultados_futuro)]
    semanas_fut = range(53, 71)
    for i, s in enumerate(semanas_fut):
        vals = [resultados_futuro[n][i] if i < len(resultados_futuro[n]) else 0.0
                for n in resultados_futuro]
        lineas.append(
            f"  {s:>4}  " + "  ".join(f"{v:>12.2f}" for v in vals)
        )

    lineas += ["", sep,
               "  Generado con scikit-learn + TensorFlow/Keras",
               "  Floridablanca, Santander — Colombia — 2023", sep]

    with open('reporte_ml_dengue.txt', 'w', encoding='utf-8') as f:
        f.write("\n".join(lineas))
    print("📄  reporte_ml_dengue.txt  guardado\n")


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

def generar_dashboard_html(datos_json_str: str):
    """
    Genera dengue_dashboard.html con los datos del modelo embebidos
    directamente en el HTML. Funciona con doble clic sin servidor.
    """
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Dengue Floridablanca 2023 — Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
:root{{--bg:#0b0d12;--bg2:#12151d;--bg3:#181c27;--border:rgba(255,255,255,0.07);--border2:rgba(255,255,255,0.13);--text:#e8eaf0;--text2:#8b90a0;--text3:#4a4f60;--teal:#2dd4bf;--red:#f87171;--amber:#fbbf24;--purple:#a78bfa;--green:#4ade80;}}
*{{margin:0;padding:0;box-sizing:border-box;}}
body{{background:var(--bg);color:var(--text);font-family:'IBM Plex Sans',sans-serif;font-size:14px;line-height:1.6;}}
header{{border-bottom:1px solid var(--border);padding:18px 28px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;background:rgba(11,13,18,0.93);backdrop-filter:blur(12px);z-index:100;}}
.hdot{{width:9px;height:9px;border-radius:50%;background:var(--teal);box-shadow:0 0 7px var(--teal);animation:pdot 2s ease-in-out infinite;flex-shrink:0;}}
@keyframes pdot{{0%,100%{{opacity:1}}50%{{opacity:.4}}}}
.htitle{{font-family:'IBM Plex Mono',monospace;font-size:12px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;}}
.hsub{{font-size:10px;color:var(--text3);font-family:'IBM Plex Mono',monospace;letter-spacing:.04em;}}
.hbadge{{font-family:'IBM Plex Mono',monospace;font-size:10px;padding:4px 10px;border-radius:4px;border:1px solid rgba(45,212,191,.3);color:var(--teal);background:rgba(45,212,191,.06);}}
main{{padding:24px 28px;max-width:1400px;margin:0 auto;}}
.stats-row{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:22px;}}
.sc{{background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:14px 16px;position:relative;overflow:hidden;transition:border-color .2s;}}
.sc:hover{{border-color:var(--border2);}}
.sc::before{{content:'';position:absolute;top:0;left:0;right:0;height:2px;border-radius:10px 10px 0 0;}}
.sc.teal::before{{background:var(--teal)}}.sc.red::before{{background:var(--red)}}.sc.amber::before{{background:var(--amber)}}.sc.purple::before{{background:var(--purple)}}.sc.green::before{{background:var(--green)}}
.sl{{font-size:10px;color:var(--text3);font-family:'IBM Plex Mono',monospace;letter-spacing:.08em;text-transform:uppercase;margin-bottom:5px;}}
.sv{{font-size:24px;font-weight:600;font-family:'IBM Plex Mono',monospace;line-height:1.1;}}
.sf{{font-size:11px;color:var(--text2);margin-top:3px;}}
.stitle{{font-size:10px;font-family:'IBM Plex Mono',monospace;color:var(--text3);letter-spacing:.12em;text-transform:uppercase;margin-bottom:10px;display:flex;align-items:center;gap:8px;}}
.stitle::after{{content:'';flex:1;height:1px;background:var(--border);}}
.mgrid{{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:18px;}}
.mbtn{{padding:6px 14px;border-radius:6px;border:1px solid var(--border2);background:var(--bg2);color:var(--text2);font-size:11px;font-family:'IBM Plex Mono',monospace;cursor:pointer;transition:all .15s;letter-spacing:.03em;}}
.mbtn:hover{{background:var(--bg3);color:var(--text);}}
.mbtn.active{{color:#0b0d12;font-weight:600;}}
.abox{{display:flex;align-items:center;gap:10px;padding:11px 14px;border-radius:8px;border:1px solid;margin-bottom:18px;font-size:13px;flex-wrap:wrap;}}
.adot{{width:7px;height:7px;border-radius:50%;flex-shrink:0;}}
.alabel{{font-family:'IBM Plex Mono',monospace;font-size:10px;font-weight:600;letter-spacing:.08em;padding:2px 8px;border-radius:4px;}}
.otag{{font-size:10px;font-family:'IBM Plex Mono',monospace;padding:2px 8px;border-radius:4px;background:rgba(248,113,113,.1);border:1px solid rgba(248,113,113,.3);color:var(--red);margin-left:auto;}}
.mics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:9px;margin-bottom:18px;}}
.mic{{background:var(--bg2);border:1px solid var(--border);border-radius:8px;padding:11px 13px;}}
.micl{{font-size:10px;color:var(--text3);font-family:'IBM Plex Mono',monospace;text-transform:uppercase;letter-spacing:.08em;margin-bottom:3px;}}
.micv{{font-size:20px;font-weight:600;font-family:'IBM Plex Mono',monospace;}}
.mics2{{font-size:11px;color:var(--text2);margin-top:2px;}}
.cw{{background:var(--bg2);border:1px solid var(--border);border-radius:12px;padding:18px;margin-bottom:18px;}}
.ch{{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:14px;flex-wrap:wrap;gap:10px;}}
.ct{{font-size:13px;font-weight:500;}}
.cm{{font-size:11px;color:var(--text2);margin-top:2px;font-family:'IBM Plex Mono',monospace;}}
.cbdgs{{display:flex;gap:7px;flex-wrap:wrap;}}
.cbdg{{font-size:10px;font-family:'IBM Plex Mono',monospace;padding:3px 9px;border-radius:4px;border:1px solid;}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:18px;}}
@media(max-width:750px){{.two{{grid-template-columns:1fr;}}}}
.tw{{background:var(--bg2);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:18px;}}
.th2{{padding:12px 18px;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;align-items:center;}}
.tht{{font-size:13px;font-weight:500;}}
table{{width:100%;border-collapse:collapse;}}
thead tr{{border-bottom:1px solid var(--border);}}
thead th{{padding:9px 14px;text-align:left;font-size:10px;font-family:'IBM Plex Mono',monospace;color:var(--text3);letter-spacing:.1em;text-transform:uppercase;font-weight:500;}}
tbody tr{{border-bottom:1px solid var(--border);transition:background .1s;}}
tbody tr:last-child{{border-bottom:none;}}
tbody tr:hover{{background:rgba(255,255,255,.02);}}
tbody td{{padding:8px 14px;font-size:12px;}}
.tdm{{font-family:'IBM Plex Mono',monospace;font-weight:500;color:var(--text2);}}
.tdv{{font-family:'IBM Plex Mono',monospace;font-weight:600;}}
.tup{{color:var(--red);font-size:11px;}}.tdn{{color:var(--green);font-size:11px;}}.teq{{color:var(--text3);font-size:11px;}}
.pill{{display:inline-block;font-size:10px;font-family:'IBM Plex Mono',monospace;font-weight:600;padding:2px 7px;border-radius:4px;letter-spacing:.05em;}}
.pa{{background:rgba(248,113,113,.12);color:#f87171;border:1px solid rgba(248,113,113,.3);}}
.pm{{background:rgba(251,191,36,.12);color:#fbbf24;border:1px solid rgba(251,191,36,.3);}}
.pb{{background:rgba(74,222,128,.12);color:#4ade80;border:1px solid rgba(74,222,128,.3);}}
footer{{border-top:1px solid var(--border);padding:14px 28px;font-size:10px;color:var(--text3);font-family:'IBM Plex Mono',monospace;display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;}}
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:12px">
    <div class="hdot"></div>
    <div>
      <div class="htitle">Dengue Floridablanca — Dashboard de Predicción</div>
      <div class="hsub">Semillero de Investigación en Epidemiología · 2023</div>
    </div>
  </div>
  <div class="hbadge">ML + MCO + LSTM</div>
</header>
<div id="app">
<main>
  <div class="stats-row" id="stats-row"></div>
  <div class="stitle">Seleccionar modelo</div>
  <div class="mgrid" id="mgrid"></div>
  <div class="abox" id="abox"></div>
  <div class="mics" id="mics"></div>
  <div class="stitle">Ajuste en muestra + Proyección semanas 53–70</div>
  <div class="cw">
    <div class="ch">
      <div><div class="ct" id="ct"></div><div class="cm" id="cm"></div></div>
      <div class="cbdgs" id="cbdgs"></div>
    </div>
    <div style="height:330px"><canvas id="mainChart"></canvas></div>
  </div>
  <div class="stitle">Detalle por período</div>
  <div class="two">
    <div class="cw">
      <div class="ch"><div><div class="ct">Datos reales 2023</div><div class="cm">semanas 1–52</div></div></div>
      <div style="height:190px"><canvas id="realChart"></canvas></div>
    </div>
    <div class="cw">
      <div class="ch"><div><div class="ct" id="pct">Proyección</div><div class="cm">semanas 53–70</div></div></div>
      <div style="height:190px"><canvas id="predChart"></canvas></div>
    </div>
  </div>
  <div class="stitle">Tabla semana a semana — proyección 53 a 70</div>
  <div class="tw">
    <div class="th2"><span class="tht" id="tnm">Predicciones</span><span style="font-size:11px;color:var(--text3);font-family:'IBM Plex Mono',monospace">18 semanas</span></div>
    <table><thead><tr><th>Semana</th><th>Casos pred.</th><th>Tendencia</th><th>Alerta</th><th>Interpretación</th></tr></thead>
    <tbody id="ptable"></tbody></table>
  </div>
  <div class="stitle">Comparación de todos los modelos</div>
  <div class="tw">
    <table><thead><tr><th>Modelo</th><th>R²</th><th>RMSE</th><th>MAE</th><th>Tipo</th><th>Confianza</th></tr></thead>
    <tbody id="mtable"></tbody></table>
  </div>
</main>
<footer>
  <span>Semillero de Investigación en Epidemiología · Floridablanca, Santander · Colombia · 2023</span>
  <span id="footer-models"></span>
</footer>
</div>
<script>
// ── DATOS EMBEBIDOS DIRECTAMENTE (generados por dengue_ml_completo.py) ──
const D = {datos_json_str};

const COLORS = {{'Ensemble':'#2dd4bf','Fourier N=20 (MCO)':'#a78bfa','Random Forest':'#fde68a','Gradient Boosting':'#fca5a5','SVR':'#c4b5fd','XGBoost':'#fdba74','LSTM Bidireccional':'#f9a8d4'}};
function colorOf(n){{for(const k in COLORS)if(n.includes(k.split(' ')[0]))return COLORS[k];return COLORS[n]||'#8b90a0';}}
function alerta(v){{
  if(v>=50)return{{label:'ALTO',cls:'pa',color:'#f87171',bg:'rgba(248,113,113,.08)',border:'rgba(248,113,113,.25)',dot:'#f87171'}};
  if(v>=30)return{{label:'MODERADO',cls:'pm',color:'#fbbf24',bg:'rgba(251,191,36,.08)',border:'rgba(251,191,36,.25)',dot:'#fbbf24'}};
  return{{label:'BAJO',cls:'pb',color:'#4ade80',bg:'rgba(74,222,128,.08)',border:'rgba(74,222,128,.25)',dot:'#4ade80'}};
}}
let active='';
let mChart=null,rChart=null,pChart=null;
const gridCfg={{color:'rgba(255,255,255,0.035)',drawBorder:false}};
const ticksCfg={{color:'#4a4f60',font:{{family:'IBM Plex Mono',size:10}}}};
const ttCfg={{backgroundColor:'#181c27',borderColor:'rgba(255,255,255,.1)',borderWidth:1,titleColor:'#e8eaf0',bodyColor:'#8b90a0',padding:10}};

function renderStats(){{
  const real=D.datos_reales.casos;
  const total=real.reduce((a,b)=>a+b,0);
  const pico=Math.max(...real);
  const picoSem=D.datos_reales.semanas[real.indexOf(pico)];
  const avg=(total/real.length).toFixed(1);
  const mods=Object.keys(D.metricas);
  const mejorR2=Math.max(...mods.map(m=>D.metricas[m].r2)).toFixed(3);
  const mejorNom=mods.sort((a,b)=>D.metricas[b].r2-D.metricas[a].r2)[0];
  document.getElementById('stats-row').innerHTML=`
    <div class="sc teal"><div class="sl">Total casos 2023</div><div class="sv" style="color:var(--teal)">${{total.toLocaleString()}}</div><div class="sf">52 semanas registradas</div></div>
    <div class="sc red"><div class="sl">Semana pico</div><div class="sv" style="color:var(--red)">${{pico}}</div><div class="sf">Semana ${{picoSem}} — máximo histórico</div></div>
    <div class="sc amber"><div class="sl">Promedio semanal</div><div class="sv" style="color:var(--amber)">${{avg}}</div><div class="sf">casos / semana</div></div>
    <div class="sc purple"><div class="sl">Modelos evaluados</div><div class="sv" style="color:var(--purple)">${{mods.length}}</div><div class="sf">MCO · ML · Deep Learning</div></div>
    <div class="sc green"><div class="sl">Mejor R²</div><div class="sv" style="color:var(--green)">${{mejorR2}}</div><div class="sf">${{mejorNom}}</div></div>`;
}}
function renderGrid(){{
  const mods=Object.keys(D.predicciones_futuro);
  document.getElementById('mgrid').innerHTML=mods.map(name=>{{
    const c=colorOf(name),isA=name===active;
    return `<button class="mbtn${{isA?' active':''}}" style="${{isA?`background:${{c}};border-color:${{c}};color:#0b0d12`:`border-color:${{c}}44;color:${{c}}`}}" onclick="sel('${{name}}')">${{name}}</button>`;
  }}).join('');
}}
function renderAlert(){{
  const pred=D.predicciones_futuro[active];
  const avg=pred.reduce((a,b)=>a+b,0)/pred.length;
  const a=alerta(avg),m=D.metricas[active]||{{}};
  const sob=m.r2>=0.9999;
  const el=document.getElementById('abox');
  el.style.cssText=`background:${{a.bg}};border-color:${{a.border}}`;
  el.innerHTML=`<div class="adot" style="background:${{a.dot}};box-shadow:0 0 5px ${{a.dot}}"></div>
    <span style="color:${{a.color}};font-size:12px">Nivel de alerta proyectado semanas 53–70:</span>
    <span class="alabel" style="background:${{a.bg}};color:${{a.color}};border:1px solid ${{a.border}}">${{a.label}}</span>
    <span style="color:${{a.color}};font-size:13px;font-weight:500">${{avg.toFixed(1)}} casos/sem promedio</span>
    ${{sob?'<span class="otag">⚠ R²=1.0 sobreajuste — proyección poco confiable</span>':''}}`;
}}
function renderMics(){{
  const pred=D.predicciones_futuro[active],c=colorOf(active),m=D.metricas[active]||{{}};
  const avg=+(pred.reduce((a,b)=>a+b,0)/pred.length).toFixed(1);
  const max=Math.max(...pred),min=Math.min(...pred);
  const maxS=D.semanas_futuro[pred.indexOf(max)],minS=D.semanas_futuro[pred.indexOf(min)];
  document.getElementById('mics').innerHTML=`
    <div class="mic"><div class="micl">Promedio 53–70</div><div class="micv" style="color:${{c}}">${{avg}}</div><div class="mics2">casos / semana</div></div>
    <div class="mic"><div class="micl">Pico proyectado</div><div class="micv" style="color:${{c}}">${{max}}</div><div class="mics2">semana ${{maxS}}</div></div>
    <div class="mic"><div class="micl">Mínimo proyectado</div><div class="micv" style="color:${{c}}">${{min}}</div><div class="mics2">semana ${{minS}}</div></div>
    <div class="mic"><div class="micl">R² del modelo</div><div class="micv" style="color:${{c}}">${{m.r2!==undefined?m.r2.toFixed(4):'—'}}</div><div class="mics2">${{m.tipo||'—'}}</div></div>
    <div class="mic"><div class="micl">RMSE</div><div class="micv" style="color:${{c}}">${{m.rmse!==undefined?m.rmse.toFixed(2):'—'}}</div><div class="mics2">casos / sem</div></div>
    <div class="mic"><div class="micl">MAE</div><div class="micv" style="color:${{c}}">${{m.mae!==undefined?m.mae.toFixed(2):'—'}}</div><div class="mics2">casos / sem</div></div>`;
}}
function buildMainChart(){{
  const ctx=document.getElementById('mainChart').getContext('2d');
  if(mChart)mChart.destroy();
  const c=colorOf(active),real=D.datos_reales,pred=D.predicciones_futuro[active];
  const muestra=D.predicciones_muestra[active]||[];
  const m=D.metricas[active]||{{}};
  document.getElementById('ct').textContent=`${{active}} — ajuste en muestra + proyección`;
  document.getElementById('cm').textContent=`R²=${{m.r2!==undefined?m.r2.toFixed(4):'—'}} · RMSE=${{m.rmse!==undefined?m.rmse.toFixed(2):'—'}} · ${{m.tipo||''}}`;
  document.getElementById('pct').textContent=`${{active}} — semanas 53–70`;
  document.getElementById('cbdgs').innerHTML=`
    <span class="cbdg" style="color:rgba(255,255,255,.5);border-color:rgba(255,255,255,.12)">datos reales</span>
    <span class="cbdg" style="color:${{c}};border-color:${{c}}44">ajuste</span>
    <span class="cbdg" style="color:${{c}};border-color:${{c}}88">proyección</span>`;
  mChart=new Chart(ctx,{{type:'line',data:{{datasets:[
    {{label:'Datos reales 2023',data:real.semanas.map((s,i)=>{{return{{x:s,y:real.casos[i]}}}})  ,borderColor:'rgba(255,255,255,0.45)',backgroundColor:'rgba(255,255,255,0.85)',pointRadius:3,pointHoverRadius:6,borderWidth:1.5,tension:0.3,order:3}},
    {{label:`${{active}} — ajuste`,data:real.semanas.map((s,i)=>{{return{{x:s,y:muestra[i]||null}}}}),borderColor:c+'99',backgroundColor:'transparent',pointRadius:0,borderWidth:1.5,tension:0.4,borderDash:[4,3],order:4}},
    {{label:`${{active}} — proyección`,data:D.semanas_futuro.map((s,i)=>{{return{{x:s,y:pred[i]}}}}),borderColor:c,backgroundColor:c+'1a',pointRadius:4.5,pointHoverRadius:7,borderWidth:2.5,tension:0.35,fill:true,order:1,pointBackgroundColor:c,pointBorderColor:'#0b0d12',pointBorderWidth:1.5}}
  ]}},options:{{responsive:true,maintainAspectRatio:false,animation:{{duration:450}},
    plugins:{{legend:{{labels:{{color:'#8b90a0',font:{{family:'IBM Plex Mono',size:10}},boxWidth:12,padding:14}}}},tooltip:{{...ttCfg,callbacks:{{label:c=>`  ${{c.dataset.label}}: ${{c.parsed.y}} casos`}}}}}},
    scales:{{x:{{type:'linear',min:1,max:72,grid:gridCfg,ticks:{{...ticksCfg,stepSize:4}},title:{{display:true,text:'Semana epidemiológica',color:'#4a4f60',font:{{family:'IBM Plex Mono',size:10}}}}}},y:{{min:0,max:Math.max(...D.datos_reales.casos)*1.2,grid:gridCfg,ticks:ticksCfg,title:{{display:true,text:'Casos de dengue',color:'#4a4f60',font:{{family:'IBM Plex Mono',size:10}}}}}}}}
  }}}});
  const orig=mChart.draw.bind(mChart);
  mChart.draw=function(){{orig();const xS=this.scales['x'],yS=this.scales['y'],x=xS.getPixelForValue(52);this.ctx.save();this.ctx.setLineDash([5,4]);this.ctx.strokeStyle='rgba(248,113,113,.4)';this.ctx.lineWidth=1.2;this.ctx.beginPath();this.ctx.moveTo(x,yS.top);this.ctx.lineTo(x,yS.bottom);this.ctx.stroke();this.ctx.setLineDash([]);this.ctx.font='10px IBM Plex Mono';this.ctx.fillStyle='rgba(248,113,113,.55)';this.ctx.fillText('← 2023 | predicción →',x-115,yS.top+13);this.ctx.restore();}};
}}
function buildRealChart(){{
  const ctx=document.getElementById('realChart').getContext('2d');
  if(rChart)rChart.destroy();
  const real=D.datos_reales;
  rChart=new Chart(ctx,{{type:'bar',data:{{labels:real.semanas,datasets:[{{label:'Casos reales',data:real.casos,backgroundColor:real.casos.map(v=>v>=50?'rgba(248,113,113,.55)':v>=30?'rgba(251,191,36,.5)':'rgba(45,212,191,.4)'),borderColor:real.casos.map(v=>v>=50?'#f87171':v>=30?'#fbbf24':'#2dd4bf'),borderWidth:1,borderRadius:3}}]}},options:{{responsive:true,maintainAspectRatio:false,animation:{{duration:350}},plugins:{{legend:{{display:false}},tooltip:{{...ttCfg,callbacks:{{label:c=>`Sem ${{c.label}}: ${{c.parsed.y}} casos`}}}}}},scales:{{x:{{grid:gridCfg,ticks:{{...ticksCfg,maxTicksLimit:10}}}},y:{{min:0,grid:gridCfg,ticks:ticksCfg}}}}}}}});
}}
function buildPredChart(){{
  const ctx=document.getElementById('predChart').getContext('2d');
  if(pChart)pChart.destroy();
  const pred=D.predicciones_futuro[active];
  pChart=new Chart(ctx,{{type:'bar',data:{{labels:D.semanas_futuro,datasets:[{{label:active,data:pred,backgroundColor:pred.map(v=>v>=50?'rgba(248,113,113,.55)':v>=30?'rgba(251,191,36,.5)':'rgba(74,222,128,.45)'),borderColor:pred.map(v=>v>=50?'#f87171':v>=30?'#fbbf24':'#4ade80'),borderWidth:1,borderRadius:3}}]}},options:{{responsive:true,maintainAspectRatio:false,animation:{{duration:350}},plugins:{{legend:{{display:false}},tooltip:{{...ttCfg,callbacks:{{label:c=>`Sem ${{c.label}}: ${{c.parsed.y}} casos`}}}}}},scales:{{x:{{grid:gridCfg,ticks:{{...ticksCfg,maxTicksLimit:10}}}},y:{{min:0,grid:gridCfg,ticks:ticksCfg}}}}}}}});
}}
function renderTable(){{
  const pred=D.predicciones_futuro[active],c=colorOf(active);
  document.getElementById('tnm').textContent=`Proyección — ${{active}}`;
  document.getElementById('ptable').innerHTML=pred.map((v,i)=>{{
    const s=D.semanas_futuro[i],a=alerta(v);
    const trend=i>0?(v>pred[i-1]?'↑':v<pred[i-1]?'↓':'→'):'→';
    const tc=trend==='↑'?'tup':trend==='↓'?'tdn':'teq';
    const interp=v>=50?'Vigilancia activa recomendada':v>=30?'Monitoreo continuo':'Situación bajo control';
    return `<tr><td class="tdm">Sem ${{s}}</td><td class="tdv" style="color:${{c}}">${{v}}</td><td class="${{tc}}">${{trend}}</td><td><span class="pill ${{a.cls}}">${{a.label}}</span></td><td style="color:var(--text2)">${{interp}}</td></tr>`;
  }}).join('');
}}
function renderModelsTable(){{
  const mods=Object.keys(D.metricas).sort((a,b)=>D.metricas[b].r2-D.metricas[a].r2);
  document.getElementById('mtable').innerHTML=mods.map(name=>{{
    const m=D.metricas[name],c=colorOf(name),isA=name===active;
    const sob=m.r2>=0.9999;
    const conf=sob?'<span style="color:var(--red)">Baja ⚠</span>':m.r2>=0.96?'<span style="color:var(--green)">Alta</span>':m.r2>=0.90?'<span style="color:var(--amber)">Media-Alta</span>':'<span style="color:var(--amber)">Media</span>';
    return `<tr style="${{isA?`background:${{c}}0a`:''}}"><td><span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${{c}};margin-right:7px;vertical-align:middle"></span><span style="font-weight:${{isA?600:400}};color:${{isA?c:'var(--text)'}}">${{name}}${{isA?' ◀':''}}</span></td><td style="font-family:'IBM Plex Mono',monospace;font-weight:500;color:${{sob?'var(--red)':c}}">${{m.r2.toFixed(4)}}</td><td style="font-family:'IBM Plex Mono',monospace;color:var(--text2)">${{m.rmse.toFixed(2)}}</td><td style="font-family:'IBM Plex Mono',monospace;color:var(--text2)">${{m.mae.toFixed(2)}}</td><td style="color:var(--text2)">${{m.tipo}}</td><td>${{conf}}</td></tr>`;
  }}).join('');
}}
function sel(name){{active=name;renderGrid();renderAlert();renderMics();renderTable();renderModelsTable();buildMainChart();buildPredChart();}}
function init(){{
  const mods=Object.keys(D.predicciones_futuro);
  active=mods.includes('Ensemble')?'Ensemble':mods[0];
  renderStats();buildRealChart();
  document.getElementById('footer-models').textContent=Object.keys(D.metricas).join(' · ');
  sel(active);
}}
init();
</script>
</body>
</html>"""
    with open('dengue_dashboard.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print("🌐  dengue_dashboard.html generado  ← abre con doble clic en el navegador\n")


if __name__ == "__main__":
    print("=" * 65)
    print("  🦟 DENGUE FLORIDABLANCA 2023 — SUITE COMPLETA ML")
    print("=" * 65 + "\n")

    s = SEMANAS
    y = CASOS
    print(f"   Datos: 52 semanas  |  Total casos: {y.sum():.0f}")
    print(f"   Pico : Semana {s[np.argmax(y)]:.0f} ({y.max():.0f} casos)\n")

    resultados_semana  = {}   # predicciones en muestra
    resultados_futuro  = {}   # predicciones semanas 53-70
    metricas           = {}
    loss_lstm          = None
    lookback           = 8    # ventana LSTM

    # ─ 1. Fourier MCO (baseline) ─────────────────────────────────
    print("⚙️  [1/6] Fourier MCO N=20 ...")
    th, yp_fourier, m_f = ajustar_fourier(s, y, N=20)
    resultados_semana['Fourier N=20 (MCO)'] = yp_fourier
    resultados_futuro['Fourier N=20 (MCO)'] = evaluar_fourier(
        th, np.arange(53, 71, dtype=float))
    metricas['Fourier N=20 (MCO)'] = m_f
    m_f['tipo'] = 'Estadístico'
    print(f"      R²={m_f['r2']:.4f}   RMSE={m_f['rmse']:.4f}\n")

    # ─ 2-4. Modelos Sklearn ──────────────────────────────────────
    print("⚙️  [2/5] Entrenando modelos sklearn con CV-5 ...")
    N_FOURIER = 6
    X_train, y_train, mask = preparar_train(s, y, N_FOURIER)
    s_train = s[mask]

    sk_resultados = entrenar_sklearn(X_train, y_train)

    for nombre, res in sk_resultados.items():
        modelo = res['modelo']
        # Predicciones en muestra
        yp_sk = np.maximum(modelo.predict(X_train), 0)
        m      = calcular_metricas(y_train, yp_sk, nombre)
        m['tipo'] = 'ML Ensemble Tree / SVM'
        m['cv_r2'] = res['cv_r2']
        metricas[nombre] = m

        # Alinear con semanas completas (relleno con 0 para lags iniciales)
        yp_full = np.zeros(52)
        idxs    = np.where(mask)[0]
        for ii, pred in zip(idxs, yp_sk):
            yp_full[ii] = pred
        resultados_semana[nombre] = yp_full

        # Predicciones futuras
        pred_fut = predecir_sklearn(
            modelo, np.arange(53, 71, dtype=float), s, y, N_FOURIER)
        resultados_futuro[nombre] = pred_fut

        print(f"      {nombre:<25}  R²={m['r2']:.4f}  "
              f"RMSE={m['rmse']:.4f}  CV-R²={res['cv_r2']:.4f}±{res['cv_std']:.4f}")

    print()

    # ─ 5. LSTM ───────────────────────────────────────────────────
    if TF_OK:
        print("⚙️  [5/6] Entrenando LSTM Bidireccional (puede tardar ~30s) ...")
        model_lstm, scaler_lstm, yp_lstm_parcial, loss_lstm = \
            entrenar_lstm(y, lookback=lookback, epochs=500)

        # En muestra: el LSTM predice desde semana lookback+1
        yp_lstm_full = np.zeros(52)
        for i, p in enumerate(yp_lstm_parcial):
            yp_lstm_full[lookback + i] = p

        # Solo métricas desde semana lookback+1
        y_eval  = y[lookback:]
        yp_eval = yp_lstm_parcial[:len(y_eval)]
        m_lstm  = calcular_metricas(y_eval, yp_eval, 'LSTM Bidireccional')
        m_lstm['tipo'] = 'Deep Learning'
        metricas['LSTM Bidireccional'] = m_lstm
        resultados_semana['LSTM Bidireccional'] = yp_lstm_full

        # Predicciones futuras
        pred_fut_lstm = predecir_lstm(
            model_lstm, scaler_lstm, y,
            np.arange(53, 71, dtype=float), lookback)
        resultados_futuro['LSTM Bidireccional'] = pred_fut_lstm

        print(f"      LSTM Bidireccional            "
              f"R²={m_lstm['r2']:.4f}  RMSE={m_lstm['rmse']:.4f}")
        print(f"      (R² calculado sobre semanas {lookback+1}–52)\n")
    else:
        print("⚠️  LSTM omitido — TensorFlow no disponible\n")

    # ─ 6. Ensemble ───────────────────────────────────────────────
    print("⚙️  [6/6] Calculando Ensemble ponderado por R² ...")
    preds_ens_semana = {k: resultados_semana[k] for k in resultados_semana}
    yp_ens, pesos    = ensemble_ponderado(preds_ens_semana, metricas)
    m_ens = calcular_metricas(y, yp_ens, 'Ensemble')
    m_ens['tipo'] = 'Ensemble'
    metricas['Ensemble'] = m_ens
    resultados_semana['Ensemble'] = yp_ens

    preds_fut_ens = {k: resultados_futuro[k] for k in resultados_futuro}
    yp_fut_ens, _ = ensemble_ponderado(preds_fut_ens, metricas)
    resultados_futuro['Ensemble'] = yp_fut_ens

    print(f"      Ensemble ponderado               "
          f"R²={m_ens['r2']:.4f}  RMSE={m_ens['rmse']:.4f}\n")
    print("      Pesos del ensemble:")
    for nombre, peso in sorted(pesos.items(), key=lambda x: -x[1]):
        print(f"        {nombre:<35}  {peso*100:.1f}%")
    print()

    # ─ Tabla final ───────────────────────────────────────────────
    imprimir_tabla_comparacion(list(metricas.values()))

    # ─ Gráficas ──────────────────────────────────────────────────
    print("📊  Generando gráficas ...")
    graficas_completas(
        s, y,
        resultados_semana,
        resultados_futuro,
        metricas,
        loss_lstm=loss_lstm
    )

    # ─ Reporte texto ──────────────────────────────────────────────
    guardar_reporte_ml(metricas, pesos, resultados_futuro)

    # ─ Exportar JSON para el dashboard HTML ───────────────────────
    # Este JSON conecta exactamente las predicciones del modelo
    # con el dashboard visual. Mismos números, sin aproximaciones.
    import json

    datos_dashboard = {
        "datos_reales": {
            "semanas": [int(x) for x in s.tolist()],
            "casos":   [int(x) for x in y.tolist()]
        },
        "metricas": {
            nombre: {
                "r2":   round(float(m['r2']),   6),
                "rmse": round(float(m['rmse']),  4),
                "mae":  round(float(m['mae']),   4),
                "tipo": m.get('tipo', '-')
            }
            for nombre, m in metricas.items()
        },
        "predicciones_muestra": {
            nombre: [round(float(v), 2) for v in pred.tolist()]
            for nombre, pred in resultados_semana.items()
        },
        "predicciones_futuro": {
            nombre: [round(float(v), 2) for v in pred.tolist()]
            for nombre, pred in resultados_futuro.items()
        },
        "semanas_futuro": list(range(53, 71)),
        "pesos_ensemble": {
            k: round(float(v), 6) for k, v in pesos.items()
        }
    }

    with open('datos_dashboard.json', 'w', encoding='utf-8') as f:
        json.dump(datos_dashboard, f, ensure_ascii=False, indent=2)
    print("📊  datos_dashboard.json exportado\n")

    # ─ Generar dashboard HTML con datos embebidos ─────────────────
    # Los datos se inyectan directamente en el HTML para que funcione
    # al abrirlo con doble clic sin necesidad de servidor local.
    datos_json_str = json.dumps(datos_dashboard, ensure_ascii=False)
    generar_dashboard_html(datos_json_str)

    # ─ Resumen final ─────────────────────────────────────────────
    mejor = max(metricas.values(), key=lambda x: x['r2'])
    print("=" * 65)
    print("  ✅  COMPLETADO")
    print(f"  🏆  Mejor modelo   : {mejor['nombre']}")
    print(f"      R²             : {mejor['r2']:.6f}")
    print(f"      RMSE           : {mejor['rmse']:.4f} casos/semana")
    print()
    print("  📁  Archivos generados:")
    print("      dengue_ml_completo.png")
    print("      reporte_ml_dengue.txt")
    print("      datos_dashboard.json")
    print("      dengue_dashboard.html  ← abre con doble clic")
    print("=" * 65)