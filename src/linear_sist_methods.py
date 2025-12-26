# -*- coding: utf-8 -*-
"""
Python 3
05 / 07 / 2024
@author: z_tjona

"I find that I don't understand things unless I try to program them."
-Donald E. Knuth
"""

# ----------------------------- logging --------------------------
import logging
from sys import stdout
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    stream=stdout,
    datefmt="%m-%d %H:%M:%S",
)
logging.info(datetime.now())

import numpy as np


# ####################################################################
# ####################################################################
# ####################################################################
def eliminacion_gaussiana(A: np.ndarray | list[list[float | int]]) -> tuple[np.ndarray, dict]:
    """Resuelve un sistema mediante eliminacion gaussiana.
    Retorna: (solucion, diccionario_metricas)
    """
    # SIEMPRE convertimos a float
    A = np.array(A, dtype=float) 
    
    assert A.shape[0] == A.shape[1] - 1, "La matriz A debe ser de tamano n-by-(n+1)."
    n = A.shape[0]

    # Inicializamos contadores
    sumas = 0
    restas = 0
    mults = 0
    divs = 0
    intercambios = 0

    for i in range(0, n - 1):  # loop por columna
        p = None
        for pi in range(i, n):
            if A[pi, i] == 0: continue
            if p is None: p = pi; continue
            if abs(A[pi, i]) < abs(A[p, i]): p = pi

        if p is None: raise ValueError("No existe solucion unica.")

        if p != i:
            # Swap
            intercambios += 1
            logging.debug(f"Intercambiando filas {i} y {p}")
            _aux = A[i, :].copy()
            A[i, :] = A[p, :].copy()
            A[p, :] = _aux

        for j in range(i + 1, n):
            m = A[j, i] / A[i, i]
            divs += 1 # 1 division para m

            # Operacion: A[j, i:] = A[j, i:] - m * A[i, i:]
            # Elementos a operar en la fila: (n+1) - i
            n_elementos = (n + 1) - i
            
            mults += n_elementos # m * elemento
            restas += n_elementos # fila - resultado
            
            A[j, i:] = A[j, i:] - m * A[i, i:]

        logging.info(f"\n{A}")

    if A[n - 1, n - 1] == 0: raise ValueError("No existe solucion unica.")

    # Sustitucion hacia atras
    solucion = np.zeros(n)
    solucion[n - 1] = A[n - 1, n] / A[n - 1, n - 1]
    divs += 1 # Division inicial

    for i in range(n - 2, -1, -1):
        suma = 0
        for j in range(i + 1, n):
            suma += A[i, j] * solucion[j]
            mults += 1 # mult en la suma
            sumas += 1 # la suma en si
            
        solucion[i] = (A[i, n] - suma) / A[i, i]
        restas += 1 # b - suma
        divs += 1   # division final

    # Imprimir reporte solicitado
    print(f"Intercambios: {intercambios}")
    print(f"Sumas: {sumas}")
    print(f"Restas: {restas}")
    print(f"Multiplicaciones: {mults}")
    print(f"Divisiones: {divs}")
    
    # Guardamos todo en un diccionario para la grafica
    metricas = {
        'intercambios': intercambios,
        'sumas': sumas,
        'restas': restas,
        'mults': mults,
        'divs': divs
    }
    
    return solucion, metricas


# ####################################################################
def gauss_jordan(A: np.ndarray | list[list[float | int]]) -> tuple[np.ndarray, dict]:
    """Resuelve un sistema mediante Gauss-Jordan.
    Retorna: (solucion, diccionario_metricas)
    """
    A = np.array(A, dtype=float)
    
    assert A.shape[0] == A.shape[1] - 1, "La matriz A debe ser de tamano n-by-(n+1)."
    n = A.shape[0]

    sumas = 0
    restas = 0
    mults = 0
    divs = 0
    intercambios = 0

    for i in range(n):
        p = None
        for pi in range(i, n):
            if A[pi, i] == 0: continue
            if p is None: p = pi; continue
            if abs(A[pi, i]) < abs(A[p, i]): p = pi
        
        if p is None: raise ValueError("No existe solucion unica.")

        if p != i:
            intercambios += 1
            logging.debug(f"Intercambiando filas {i} y {p}")
            _aux = A[i, :].copy()
            A[i, :] = A[p, :].copy()
            A[p, :] = _aux

        # Normalizar fila pivote: A[i, :] / pivot
        pivot = A[i, i]
        # Dividimos toda la fila (n+1 elementos)
        divs += (n + 1)
        A[i, :] = A[i, :] / pivot

        # Eliminacion
        for j in range(n):
            if i != j:
                factor = A[j, i]
                # A[j, :] - factor * A[i, :]
                # Operamos sobre toda la fila (n+1 elementos)
                mults += (n + 1)
                restas += (n + 1)
                
                A[j, :] = A[j, :] - factor * A[i, :]

        logging.info(f"\n{A}")

    solucion = A[:, -1]
    
    print(f"Intercambios: {intercambios}")
    print(f"Sumas: {sumas}")
    print(f"Restas: {restas}")
    print(f"Multiplicaciones: {mults}")
    print(f"Divisiones: {divs}")

    metricas = {
        'intercambios': intercambios,
        'sumas': sumas,
        'restas': restas,
        'mults': mults,
        'divs': divs
    }

    return solucion, metricas

# ####################################################################
def descomposicion_LU(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Realiza la descomposición LU de una matriz cuadrada A.
    [IMPORTANTE] No se realiza pivoteo.

    ## Parameters

    ``A``: matriz cuadrada de tamaño n-by-n.

    ## Return

    ``L``: matriz triangular inferior.

    ``U``: matriz triangular superior. Se obtiene de la matriz ``A`` después de aplicar la eliminación gaussiana.
    """

    A = np.array(
        A, dtype=float
    )  # convertir en float, porque si no, puede convertir como entero

    assert A.shape[0] == A.shape[1], "La matriz A debe ser cuadrada."
    n = A.shape[0]

    L = np.zeros((n, n), dtype=float)

    for i in range(0, n):  # loop por columna

        # --- deterimnar pivote
        if A[i, i] == 0:
            raise ValueError("No existe solución única.")

        # --- Eliminación: loop por fila
        L[i, i] = 1
        for j in range(i + 1, n):
            m = A[j, i] / A[i, i]
            A[j, i:] = A[j, i:] - m * A[i, i:]

            L[j, i] = m

        logging.info(f"\n{A}")

    if A[n - 1, n - 1] == 0:
        raise ValueError("No existe solución única.")

    return L, A


# ####################################################################
def resolver_LU(L: np.ndarray, U: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resuelve un sistema de ecuaciones lineales mediante la descomposición LU.

    ## Parameters

    ``L``: matriz triangular inferior.

    ``U``: matriz triangular superior.

    ``b``: vector de términos independientes.

    ## Return

    ``solucion``: vector con la solución del sistema de ecuaciones lineales.

    """

    n = L.shape[0]

    # --- Sustitución hacia adelante
    logging.info("Sustitución hacia adelante")

    y = np.zeros((n, 1), dtype=float)

    y[0] = b[0] / L[0, 0]

    for i in range(1, n):
        suma = 0
        for j in range(i):
            suma += L[i, j] * y[j]
        y[i] = (b[i] - suma) / L[i, i]

    logging.info(f"y = \n{y}")

    # --- Sustitución hacia atrás
    logging.info("Sustitución hacia atrás")
    sol = np.zeros((n, 1), dtype=float)

    sol[-1] = y[-1] / U[-1, -1]

    for i in range(n - 2, -1, -1):
        logging.info(f"i = {i}")
        suma = 0
        for j in range(i + 1, n):
            suma += U[i, j] * sol[j]
        logging.info(f"suma = {suma}")
        logging.info(f"U[i, i] = {U[i, i]}")
        logging.info(f"y[i] = {y[i]}")
        sol[i] = (y[i] - suma) / U[i, i]

    logging.debug(f"x = \n{sol}")
    return sol


# ####################################################################
def matriz_aumentada(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Construye la matriz aumentada de un sistema de ecuaciones lineales.

    ## Parameters

    ``A``: matriz de coeficientes.

    ``b``: vector de términos independientes.

    ## Return

    ``Ab``: matriz aumentada.

    """
    if not isinstance(A, np.ndarray):
        logging.debug("Convirtiendo A a numpy array.")
        A = np.array(A, dtype=float)
    if not isinstance(b, np.ndarray):
        b = np.array(b, dtype=float)
    assert A.shape[0] == b.shape[0], "Las dimensiones de A y b no coinciden."
    return np.hstack((A, b.reshape(-1, 1)))


# ####################################################################
def separar_m_aumentada(Ab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separa la matriz aumentada en la matriz de coeficientes y el vector de términos independientes.

    ## Parameters
    ``Ab``: matriz aumentada.

    ## Return
    ``A``: matriz de coeficientes.
    ``b``: vector de términos independientes.
    """
    logging.debug(f"Ab = \n{Ab}")
    if not isinstance(Ab, np.ndarray):
        logging.debug("Convirtiendo Ab a numpy array")
        Ab = np.array(Ab, dtype=float)
    return Ab[:, :-1], Ab[:, -1].reshape(-1, 1)
