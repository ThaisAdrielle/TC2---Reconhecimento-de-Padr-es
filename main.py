# ==========================================================
# Trabalho Computacional 2 - Reconhecimento de Padrões
# Estimação, Invertibilidade e Inversão da Matriz de Covariância
#
# Base de Dados:
# Wall Following Robot Navigation Dataset
# Arquivos utilizados:
# - sensor_readings_4.data
# - sensor_readings_24.data
#
# ==========================================================
# Atende às seguintes questões do trabalho:
#
# Q1:
# Estimar a matriz de covariância GLOBAL utilizando quatro métodos:
#
# Método 1: Somatório de produtos externos
# Método 2: Forma matricial com dados centrados
# Método 3: Forma expandida
# Método 4: Forma elemento a elemento
#
# Comparar com a função nativa do NumPy:
#
# C_ref = np.cov(X, rowvar=False, bias=True)
#
# Calcular o erro:
#
# || C_my - C_ref ||
#
# ==========================================================
#
# Q2:
# Comparar o desempenho computacional dos métodos:
#
# - Executar 100 rodadas independentes
# - Calcular:
#     Tempo médio
#     Desvio padrão
#
# Gerar gráficos:
# - Histogramas
# - Violin plots
#
# ==========================================================
#
# Q3:
# Escolher o método mais rápido e analisar:
#
# - Posto da matriz
# - Número de condicionamento
#
# Para:
# - Matriz global
# - Matrizes de covariância por classe
#
# ==========================================================
#
# Q4:
# Inverter as matrizes de covariância:
#
# - Matriz global
# - Matrizes por classe
#
# Aplicar regularização se necessário:
#
# C = C + epsilon * I
#
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time

# ============================================================
# CONFIGURAÇÕES
# ============================================================

N_RODADAS = 100
COND_THRESHOLD = 1e12
REG_EPS = 1e-5

# ============================================================
# MÉTODOS
# ============================================================

def method_1(X):
    """Método 1: Somatório de produtos externos"""
    N, p = X.shape
    mu = np.mean(X, axis=0)
    C = np.zeros((p, p))
    for i in range(N):
        diff = (X[i] - mu).reshape(-1, 1)
        C += diff @ diff.T
    return C / N


def method_2(X):
    """Método 2: Forma Matricial (Matriz Centrada)"""
    N = X.shape[0]
    mu = np.mean(X, axis=0)
    Xc = X - mu
    return (Xc.T @ Xc) / N


def method_3(X):
    """Método 3: Forma Expandida (1/N X'X - mu*mu')"""
    N = X.shape[0]
    mu = np.mean(X, axis=0).reshape(-1, 1)
    return (X.T @ X) / N - (mu @ mu.T)


def method_4(X):
    """Método 4: Elemento a elemento (duplo loop nas dimensões)"""
    N, p = X.shape
    mu = np.mean(X, axis=0)
    C = np.zeros((p, p))
    for j in range(p):
        for k in range(p):
            val = 0
            for i in range(N):
                val += (X[i, j] - mu[j]) * (X[i, k] - mu[k])
            C[j, k] = val / N
    return C


# ============================================================
# FUNÇÃO PRINCIPAL
# ============================================================

def run_tc2(file_path, label, p_dims):

    print("\n===================================================")
    print(f"ANÁLISE DO DATASET: {label}")
    print("===================================================")

    # --------------------------------------------------------
    # Carregamento
    # --------------------------------------------------------
    df = pd.read_csv(file_path, header=None)
    X = df.iloc[:, :p_dims].values
    y = df.iloc[:, -1].values

    # --------------------------------------------------------
    # Q1 – Estimação Global e Norma do Erro
    # --------------------------------------------------------
    print("\nQ1 – Norma do Erro em relação à referência")

    C_ref = np.cov(X, rowvar=False, bias=True)

    methods = {
        "M1": method_1,
        "M2": method_2,
        "M3": method_3,
        "M4": method_4
    }

    for name, func in methods.items():
        C_est = func(X)
        error = np.linalg.norm(C_est - C_ref)
        print(f"{name}: ||C_my - C_ref|| = {error:.2e}")

    # --------------------------------------------------------
    # Q2 – Benchmark
    # --------------------------------------------------------
    print("\nQ2 – Benchmark (100 rodadas)")

    all_methods = {**methods, "NumPy": lambda x: np.cov(x, rowvar=False, bias=True)}
    times = {name: [] for name in all_methods}

    for _ in range(N_RODADAS):
        for name, func in all_methods.items():
            t0 = time.perf_counter()
            func(X)
            t1 = time.perf_counter()
            times[name].append(t1 - t0)

    print("\nEstatísticas de Tempo:")
    mean_times = {}
    for name in all_methods:
        mean_t = np.mean(times[name])
        std_t = np.std(times[name])
        mean_times[name] = mean_t
        print(f"{name}: Média = {mean_t:.6e}s | Desvio = {std_t:.6e}s")

    # Histogramas
    df_times = pd.DataFrame(times)
    df_times.hist(bins=20, figsize=(12, 8))
    plt.suptitle(f"Histogramas - {label}")
    plt.show()

    # Violin plot
    plt.figure(figsize=(10, 5))
    sns.violinplot(data=df_times)
    plt.title(f"Violin Plot - {label}")
    plt.show()

    # --------------------------------------------------------
    # Q3 – Escolha do método mais rápido
    # --------------------------------------------------------
    mean_no_numpy = {k: v for k, v in mean_times.items() if k != "NumPy"}
    fastest_method_name = min(mean_no_numpy, key=mean_no_numpy.get)
    fastest_method = methods[fastest_method_name]

    print(f"\nMétodo mais rápido (excluindo NumPy): {fastest_method_name}")

    # --------------------------------------------------------
    # Q3 – Invertibilidade Global
    # --------------------------------------------------------
    print("\nQ3 – Invertibilidade Global")

    C_global = fastest_method(X)
    rank_global = np.linalg.matrix_rank(C_global)
    cond_global = np.linalg.cond(C_global)

    print(f"Posto Global: {rank_global}")
    print(f"Número de Condicionamento Global: {cond_global:.2e}")
    print(f"Invertível? {rank_global == p_dims}")

    # --------------------------------------------------------
    # Q3 – Invertibilidade por Classe
    # --------------------------------------------------------
    print("\nQ3 – Invertibilidade por Classe")

    class_matrices = {}

    for cls in np.unique(y):
        X_cls = X[y == cls]
        C_cls = fastest_method(X_cls)
        rank_cls = np.linalg.matrix_rank(C_cls)
        cond_cls = np.linalg.cond(C_cls)

        print(f"\nClasse {cls}:")
        print(f"Posto: {rank_cls}")
        print(f"Condicionamento: {cond_cls:.2e}")
        print(f"Invertível? {rank_cls == p_dims}")

        class_matrices[cls] = C_cls

    # --------------------------------------------------------
    # Q4 – Inversão e Regularização
    # --------------------------------------------------------
    print("\nQ4 – Inversão e Regularização")

    def invert_and_regularize(C):
        if np.linalg.cond(C) > COND_THRESHOLD:
            print("Matriz mal condicionada → aplicando regularização")
            C = C + REG_EPS * np.eye(C.shape[0])
        return np.linalg.inv(C)

    # Global
    C_inv_global = invert_and_regularize(C_global)
    print("Inversão Global concluída.")

    # Por classe
    for cls, C_cls in class_matrices.items():
        C_inv_cls = invert_and_regularize(C_cls)
        print(f"Inversão Classe {cls} concluída.")

    print("\nANÁLISE FINALIZADA.")
    print("===================================================")


# ============================================================
# EXECUÇÃO PARA OS DOIS DATASETS
# ============================================================

run_tc2("sensor_readings_4.data", "4_Sensores", 4)
run_tc2("sensor_readings_24.data", "24_Sensores", 24)
