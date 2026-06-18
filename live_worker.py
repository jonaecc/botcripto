"""
live_worker_fixes.py
====================
Tres fixes para reducir la divergencia backtest vs live.

FIX 1: _check_pretrigger evalúa todos los hallazgos (no solo h0)
FIX 2: timeout anclado al cierre de vela, no al momento de llenado
FIX 3: features COS en _extraer_features_pretrigger (solo si usás setups v4)

INSTRUCCIONES:
  Reemplazar las funciones correspondientes en live_worker.py
  con las versiones corregidas de este archivo.
"""

import math
import numpy as np

# ─────────────────────────────────────────────────────────────────
# FIX 1 — _check_pretrigger
# ─────────────────────────────────────────────────────────────────
# PROBLEMA: el live evalúa solo hallazgos[0]. El backtest evalúa
# todos en orden y ejecuta si CUALQUIERA se cumple.
# IMPACTO: trades que pasan en backtest no pasan en live cuando
# el primer hallazgo falla pero el segundo o tercero cumple.
# ─────────────────────────────────────────────────────────────────

def _check_pretrigger_v2(features: dict, esc_data: dict) -> tuple:
    """
    FIX 1: evalúa TODOS los hallazgos en orden.
    Ejecuta si al menos el primero que tiene dato disponible cumple.
    Espejo exacto del backtest check_pretrigger().
    """
    hallazgos = esc_data.get("hallazgos", []) or []

    if not hallazgos:
        base_rate = esc_data.get("base_rate", 0.0)
        if base_rate < 0.54:
            return False, "sin_hallazgos_y_tasa_baja"
        return True, "sin_condicion"

    # Evaluar en orden — igual que el backtest
    for i, h in enumerate(hallazgos):
        feat   = h.get("feature", "")
        op     = h.get("operador", ">=")
        umbral = h.get("umbral", 0)
        val    = features.get(feat)

        if val is None:
            # Dato faltante — pasar sin bloquear (igual que backtest)
            return True, f"dato_faltante (feat={feat})"

        cumple = (val >= umbral) if op == ">=" else (val <= umbral)

        if cumple:
            lift = h.get('lift', 0)
            return True, f"ok_h{i+1} (feat={feat}, lift={lift:.2f})"
        else:
            return False, f"fail_h{i+1} (feat={feat}, val={val:.4f} {op} {umbral:.4f})"

    return False, "sin_hallazgo_cumplido"


# ─────────────────────────────────────────────────────────────────
# FIX 2 — timeout anclado al cierre de vela
# ─────────────────────────────────────────────────────────────────
# PROBLEMA: el timeout actual es now() + 150min desde el llenado.
# El backtest lo calcula desde el cierre de la vela de entrada.
# IMPACTO: desfase acumulado en cada trade.
#
# SOLUCIÓN: guardar el timestamp de cierre de la vela 15m que
# generó la señal, y calcular el timeout desde ahí.
# ─────────────────────────────────────────────────────────────────

def calcular_ts_timeout_vela(df_15m, n_velas: int = 10):
    """
    FIX 2: calcula el timeout anclado al cierre de la vela de señal.

    El cierre de la última vela cerrada del df_15m es el timestamp
    desde el que el backtest cuenta las 10 velas.

    Uso en execute_entry():
      from live_worker_fixes import calcular_ts_timeout_vela
      ts_timeout = calcular_ts_timeout_vela(self._df_cache["15m"], n_velas=10)

    En lugar de:
      ts_timeout = datetime.now(_tz.utc) + pd.Timedelta(minutes=150)
    """
    import pandas as pd
    from datetime import timezone as _tz

    try:
        if df_15m is None or len(df_15m) < 2:
            # Fallback: usar now() si no hay df
            from datetime import datetime
            return datetime.now(_tz.utc) + pd.Timedelta(minutes=n_velas * 15)

        # El índice es el timestamp de apertura de cada vela
        # La última vela cerrada = iloc[-1] (fetch_ohlcv_df descarta la en formación)
        last_closed_open = df_15m.index[-1]

        # Cierre de esa vela = apertura + 15 minutos
        last_closed_close = last_closed_open + pd.Timedelta(minutes=15)

        # Timeout = cierre de vela señal + n_velas × 15 min
        ts_timeout = last_closed_close + pd.Timedelta(minutes=n_velas * 15)

        if ts_timeout.tzinfo is None:
            ts_timeout = ts_timeout.tz_localize(_tz.utc)

        return ts_timeout

    except Exception:
        from datetime import datetime
        return datetime.now(_tz.utc) + pd.Timedelta(minutes=n_velas * 15)


# ─────────────────────────────────────────────────────────────────
# FIX 3 — features COS en _extraer_features_pretrigger
# ─────────────────────────────────────────────────────────────────
# PROBLEMA: si usás setups v4 (con omega_cos), el live no calcula
# esos features y los trades COS nunca se activan.
# SOLUCIÓN: agregar omega_cos, omega_cos_4h, fomega_cos al dict
# de features que evalúa _check_pretrigger.
#
# Solo necesario si usás pretrigger_ethusdt_setups.json del finder v4.
# Con los setups v3 originales este fix no tiene efecto.
# ─────────────────────────────────────────────────────────────────

_COS_K  = 1.1401
_COS_X0 = 0.229
_COS_W  = {"15m": 0.25, "1h": 0.40, "4h": 0.35}


def _sf(val):
    if val is None: return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except: return None


def _calcular_features_cos(ind_15m: dict, ind_1h: dict, ind_4h: dict) -> dict:
    """
    FIX 3: calcula omega_cos, omega_cos_4h, fomega_cos
    desde los indicadores ya calculados por _calcular_indicadores().

    Uso en _extraer_features_pretrigger():
      cos_feats = _calcular_features_cos(ind_15m, ind_1h, ind_4h)
      features.update(cos_feats)

    Al final del return dict, agregar:
      **_calcular_features_cos(ind_15m, ind_1h, ind_4h),
    """
    ctx_map = {
        "15m": ind_15m,
        "1h":  ind_1h,
        "4h":  ind_4h,
    }
    omegas = {}

    for tf, peso in _COS_W.items():
        ind = ctx_map.get(tf, {})
        adx = _sf(ind.get("adx"))
        if adx is not None:
            o   = min(adx / 100.0, 1.0)
            dip = _sf(ind.get("di_plus"))
            dim = _sf(ind.get("di_minus"))
            if dip is not None and dim is not None:
                o = 0.7 * o + 0.3 * min(abs(dip - dim) / 100.0, 1.0)
            omegas[tf] = o

    omega_cos = None
    if omegas:
        omega_cos = (sum(omegas[tf] * _COS_W[tf] for tf in omegas) /
                     sum(_COS_W[tf] for tf in omegas))
        if len(omegas) >= 2:
            vals = list(omegas.values())
            if float(np.std(vals)) < 0.10:
                omega_cos = min(omega_cos * 1.10, 1.0)

    adx_4h = _sf(ind_4h.get("adx"))
    omega_cos_4h = min(adx_4h / 100.0, 1.0) if adx_4h is not None else None

    fomega_cos = None
    if omega_cos is not None:
        fomega_cos = 1.0 / (1.0 + math.exp(-_COS_K * (omega_cos - _COS_X0)))

    return {
        "omega_cos":    omega_cos,
        "omega_cos_4h": omega_cos_4h,
        "fomega_cos":   fomega_cos,
    }


# ─────────────────────────────────────────────────────────────────
# RESUMEN DE CAMBIOS EN live_worker.py
# ─────────────────────────────────────────────────────────────────

INSTRUCCIONES = """
╔══════════════════════════════════════════════════════════════════╗
║  FIXES live_worker.py — divergencia backtest vs live             ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  FIX 1 — _check_pretrigger (CRÍTICO)                             ║
║  Reemplazar la función completa por _check_pretrigger_v2()       ║
║  de este archivo.                                                ║
║                                                                  ║
║  FIX 2 — timeout anclado a vela (MODERADO)                       ║
║  En execute_entry(), reemplazar:                                 ║
║    ts_timeout = datetime.now(_tz.utc) + pd.Timedelta(min=150)   ║
║  Por:                                                            ║
║    from live_worker_fixes import calcular_ts_timeout_vela        ║
║    ts_timeout = calcular_ts_timeout_vela(self._df_cache["15m"])  ║
║                                                                  ║
║  FIX 3 — features COS (solo si usás setups v4)                  ║
║  En _extraer_features_pretrigger(), al final del return dict,    ║
║  agregar:                                                        ║
║    **_calcular_features_cos(ind_15m, ind_1h, ind_4h),            ║
║  Y al inicio del archivo:                                        ║
║    from live_worker_fixes import _calcular_features_cos          ║
║                                                                  ║
║  PRIORIDAD:                                                      ║
║    FIX 1 → impacto directo en cantidad y calidad de trades       ║
║    FIX 2 → reduce ruido en timing de cierre                      ║
║    FIX 3 → solo relevante si migrás a setups v4                  ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""

if __name__ == "__main__":
    print(INSTRUCCIONES)

    # Test FIX 1
    print("=== TEST FIX 1 ===")
    esc_data = {
        "hallazgos": [
            {"feature": "adx", "operador": ">=", "umbral": 30.0, "lift": 1.5},
            {"feature": "rsi", "operador": "<=", "umbral": 45.0, "lift": 1.3},
        ],
        "base_rate": 0.58
    }

    features_test = {"adx": 25.0, "rsi": 40.0}  # adx falla, rsi pasa

    # Comportamiento VIEJO (solo h0)
    h0 = esc_data["hallazgos"][0]
    val_old = features_test.get(h0["feature"])
    cumple_old = val_old >= h0["umbral"]
    print(f"  Viejo (solo h0): cumple={cumple_old}  → trade {'EJECUTADO' if cumple_old else 'PERDIDO'}")

    # Comportamiento NUEVO (todos los hallazgos)
    passed_new, razon_new = _check_pretrigger_v2(features_test, esc_data)
    print(f"  Nuevo (todos):   cumple={passed_new}  razon={razon_new}  → trade {'EJECUTADO' if passed_new else 'PERDIDO'}")

    print("\n=== TEST FIX 3 ===")
    ind_15m_test = {"adx": 22.0, "di_plus": 18.0, "di_minus": 12.0}
    ind_1h_test  = {"adx": 28.0, "di_plus": 20.0, "di_minus": 15.0}
    ind_4h_test  = {"adx": 35.0, "di_plus": 25.0, "di_minus": 18.0}
    cos = _calcular_features_cos(ind_15m_test, ind_1h_test, ind_4h_test)
    print(f"  omega_cos:    {cos['omega_cos']:.4f}")
    print(f"  omega_cos_4h: {cos['omega_cos_4h']:.4f}")
    print(f"  fomega_cos:   {cos['fomega_cos']:.4f}")
