# Entre Memória Paramétrica e Raciocínio Sob Restrição de Hardware: Quantização Extrema, Ferramentas e Metacognição em LLMs Locais (CPU vs. GPU Não-CUDA)

Repositório oficial do *harness* experimental determinístico, protocolo pré-registrado e medições em hardware real (**Intel Core i5-7400 AVX2 + 16 GB RAM + AMD Radeon RX 580 2048SP 8 GB via Vulkan**, sem CUDA/ROCm) avaliando a dissociação entre **memória paramétrica**, **raciocínio com ferramentas locais (SQLite FTS5/BM25 + sandbox Python)** e **calibração metacognitiva** sob quantização de 8, 4 e 2 bits.

> **Periódico-alvo:** Revista Datapoint (`eISSN 3086-433X`) — Fatec Baixada Santista (Rubens Lara).

---

## 1. Benchmark de Hardware Real: Intel i5-7400 (AVX2) vs. AMD RX 580 2048SP (Vulkan)

Medições executadas com `llama.cpp b13718` (`Qwen2.5-7B-Instruct`, 7,62B parâmetros; 7.402 MiB livres de VRAM sob Windows):

| Quantização | Tamanho | CPU i5-7400 (`ngl=0`) `tg64` | RX 580 Vulkan `tg128` (`ngl`) | RX 580 Vulkan `pp512` | Ganho GPU vs. CPU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0`** *(VRAM cliff)* | 7,54 GiB | 1,73 ± 0,36 tok/s | 2,80 ± 0,13 tok/s (`ngl=22`) | 52,42 ± 14,00 tok/s | 1,62× *(gargalo PCIe/CPU)* |
| **`Q4_K_M`** *(100% VRAM)* | 4,36 GiB | **3,34 ± 0,11 tok/s** | **16,26 ± 0,95 tok/s** (`ngl=99`) | 84,55 ± 0,66 tok/s | **4,87×** *(5,81× vs. GPU Q8)* |
| **`IQ2_M`** *(100% VRAM)* | 2,58 GiB | 1,81 ± 0,58 tok/s | 13,37 ± 0,16 tok/s (`ngl=99`) | **93,42 ± 1,26 tok/s** | **7,39×** *(4,78× vs. GPU Q8)* |

---

## 2. Resultados Oficiais Pareados (200 itens × 3 quantizações = 600 avaliações reais na RX 580)

| Quantização | Bloco A: TriviaQA s/ ferramenta ($N=50$) | Bloco B1: HotpotQA + Busca ($N=50$) | Bloco B2: GSM8K + Python ($N=50$) | Bloco C: Metacognição ($N=50$) | Loops | Vazão Ponta a Ponta (±IC95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0`** | 48,0% *(R=1,00)* | 48,0% *(100% busca)* | 74,0% *(74% Py)* | **100,0%** *(0% over-call)* | 0,0% | 5,55 ± 0,24 tok/s |
| **`Q4_K_M`** | **48,0%** *(R=1,00, p=1,00)* | 44,0% *(100% busca)* | 70,0% *(86% Py)* | **100,0%** *(0% over-call)* | 0,0% | **10,44 ± 0,40 tok/s (1,88×)** |
| **`IQ2_M`** | **30,0%** *(R=0,625, **p=0,0117**)* | 36,0% *(100% busca)* | 56,0% *(70% Py · 4% loops)* | **100,0%** *(0% over-call)* | 1,0% | 7,69 ± 0,31 tok/s |

### Achados Centrais
1. **Memória paramétrica cai primeiro em 2 bits:** em `IQ2_M`, fatos puros (Bloco A) caem **-37,5%** ($R = 0{,}625$, $p_{\text{McNemar}} = 0{,}0117$), enquanto raciocínio com ferramentas cai menos ($R = 0{,}754$, $p = 0{,}0237$; diferença $R_{\text{ferramentas}} - R_{\text{fatos}} = +12{,}9\text{ pp}$).
2. **`Q4_K_M` domina a fronteira de Pareto tanto em GPU Polaris quanto em CPU AVX2:** estatisticamente indistinguível de `Q8_0` em fatos ($p = 1{,}00$) e ferramentas ($p = 0{,}481$), entregando **5,81×** a vazão `tg128` de `Q8_0` na RX 580 e **superando `IQ2_M` em velocidade** nos dois hardwares (pois *codebooks* não-lineares `IQ2` sofrem penalidade de descompactação sem instruções `int dot` nativas).
3. **Contraste mecanístico com poda estrutural:** diferentemente da poda estrutural de 50% dos neurônios MLP (*Model Condensation*, Andrade 2026), onde modelos densos passaram a acionar busca compulsivamente (98%), a quantização por importância (`IQ2_M`) preservou **100% da calibração metacognitiva explícita** (0% *over-calling* e 100% de abstenção correta no Bloco C).

---

## 3. Figuras Experimentais (300 DPI)

### Dissociação: Memória Paramétrica vs. Raciocínio com Ferramentas
![Dissociação Fatos vs. Ferramentas](results/oficial_200_qwen7b/fig1_dissociacao.png)

### Patologias Metacognitivas e Estruturais sob Quantização
![Patologias sob Quantização](results/oficial_200_qwen7b/fig2_metacognicao_patologias.png)

### Fronteira de Pareto: Desempenho vs. Vazão (AMD RX 580 Vulkan)
![Fronteira de Pareto RX 580](results/oficial_200_qwen7b/fig3_pareto_hardware.png)

---

## 4. Como Reproduzir (Windows / PowerShell)

```powershell
pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\setup_llamacpp_vulkan.ps1
powershell -ExecutionPolicy Bypass -File .\download_models.ps1 -Pack qwen7b
python src\prepare_datasets.py --mode full-api
powershell -ExecutionPolicy Bypass -File .\run_experiment_suite.ps1 -ModelPrefix Qwen2.5-7B-Instruct -Backend rx580_vulkan -DatasetDir data\full -OutDir results\oficial_200_qwen7b -LimitPerBlock 50
```
