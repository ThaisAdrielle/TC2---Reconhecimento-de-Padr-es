# Trabalho Computacional 2 - Reconhecimento de Padrões

Este repositório contém a implementação e os resultados do Trabalho Computacional 2 da disciplina de Reconhecimento de Padrões. 
O objetivo é implementar, comparar e analisar diferentes métodos de estimação da matriz de covariância, bem como avaliar sua invertibilidade e 
realizar sua inversão utilizando o conjunto de dados Wall Following Robot Navigation.

---

# Objetivo

Comparar diferentes métodos de estimação da matriz de covariância considerando:

- Precisão numérica
- Tempo de execução
- Estabilidade numérica
- Invertibilidade da matriz
- Impacto do aumento da dimensionalidade (4 e 24 sensores)

---

# Observações Atendidas

**OBS 1:** Implementação de quatro métodos distintos de estimação da matriz de covariância global e comparação com a função nativa do NumPy, utilizando a norma da diferença entre as matrizes.

**OBS 2:** Execução de 100 rodadas independentes para cada método, com cálculo de:

- Tempo médio
- Desvio-padrão

Geração de:

- Histogramas
- Violin plots

**OBS 3:** Avaliação da invertibilidade da matriz de covariância global e das matrizes por classe, utilizando:

- Posto da matriz
- Número de condicionamento

**OBS 4:** Inversão das matrizes de covariância global e por classe, com aplicação de regularização quando necessário.

---

# Métodos Implementados

Foram implementados quatro métodos de estimação da matriz de covariância:

**Método 1 — Definição estatística**

Baseado diretamente no somatório dos produtos externos.

**Método 2 — Forma matricial com dados centrados**

Utiliza operações matriciais vetorizadas.

**Método 3 — Forma expandida**

Utiliza a relação:

\[
C = \frac{1}{N}X^TX - \mu\mu^T
\]

**Método 4 — Forma elemento a elemento**

Calcula explicitamente cada elemento da matriz.

---

# Resultados Gerados

O código produz automaticamente:

- Norma do erro de cada método
- Estatísticas de tempo (média e desvio-padrão)
- Método mais rápido
- Posto das matrizes
- Número de condicionamento
- Confirmação da invertibilidade
- Histogramas dos tempos de execução
- Violin plots dos tempos de execução

Arquivos gerados:
- histogramas_4_Sensores.png
- violin_4_Sensores.png

- histogramas_24_Sensores.png
- violin_24_Sensores.png

---

# Estrutura do Projeto
TC2-Reconhecimento-de-Padroes/

│

├── main.py

├── sensor_readings_4.data

├── sensor_readings_24.data

├── histogramas_4_Sensores.png

├── violin_4_Sensores.png

├── histogramas_24_Sensores.png

├── violin_24_Sensores.png

└── README.md

---

# Tecnologias Utilizadas

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn

---

# Como Executar

Certifique-se de que os arquivos abaixo estejam na mesma pasta:

- sensor_readings_4.data
- sensor_readings_24.data

Execute:

- python main.py

Todos os resultados serão gerados automaticamente.

---

# Autor

Thaís Rodrigues

Trabalho desenvolvido para fins acadêmicos.
