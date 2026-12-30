# Entre Memória Paramétrica e Raciocínio Sob Restrição de Hardware: Quantização Extrema, Ferramentas e Metacognição em LLMs Locais (CPU vs. GPU Não-CUDA e Validação Multi-Modelo)

Repositório oficial do *harness* experimental determinístico, protocolo pré-registrado e **5.100 avaliações pareadas reais** (`600` locais em hardware acessível **Intel Core i5-7400 AVX2 + 16 GB RAM + AMD Radeon RX 580 2048SP 8 GB via Vulkan**, sem CUDA/ROCm, + **`4.500` na bateria completa pré-registrada de 500 itens × 3 modelos × 3 quantizações em NVIDIA Tesla T4 CUDA** com validação cruzada item a item Vulkan vs. CUDA).

> **Periódico-alvo:** Revista Datapoint (`eISSN 3086-433X`) — Fatec Baixada Santista (Rubens Lara).
> **Motor idêntico em todos os backends:** `llama.cpp b13718` (`5595b906d`), `temperature = 0.0`, `top_p = 1.0`, `seed = 42`, `-c 4096 -np 1`.

---

## 1. Benchmark de Hardware Real: CPU AVX2 vs. AMD RX 580 (Vulkan) vs. NVIDIA T4 (CUDA)

Medições padronizadas com `llama-bench` (`b13718`, $r = 3$):

| Modelo | Quantização | Tamanho | CPU i5-7400 `tg64` (`ngl=0`) | RX 580 Vulkan `tg128` (`ngl`) | RX 580 `pp512` | Tesla T4 CUDA `tg128` (`ngl=99`) | Tesla T4 `pp512` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-7B`** | `Q8_0` *(VRAM cliff 8 GB)* | 7,54 GiB | 1,73 ± 0,36 tok/s | 2,80 ± 0,13 (`ngl=22`) | 52,42 ± 14,00 | 28,31 ± 0,93 | 1.404,06 ± 15,58 |
| **`Qwen2.5-7B`** | **`Q4_K_M`** *(Pareto)* | 4,36 GiB | **3,34 ± 0,11 tok/s** | **16,26 ± 0,95** (`ngl=99`) | 84,55 ± 0,66 | **33,29 ± 0,49** | 1.311,31 ± 4,14 |
| **`Qwen2.5-7B`** | `IQ2_M` *(codebook)* | 2,58 GiB | 1,81 ± 0,58 tok/s | 13,37 ± 0,16 (`ngl=99`) | **93,42 ± 1,26** | 31,26 ± 0,38 | 1.169,76 ± 2,13 |
| **`Qwen2.5-3B`** | `Q8_0` / **`Q4_K_M`** / `IQ2_M` | 3,05 / 1,79 / 1,06 GiB | — | — | — | 61,65 / **78,75** / 70,54 | 2.652,9 / 2.585,5 / 2.222,1 |
| **`Meta-Llama-3.1-8B`** | `Q8_0` / **`Q4_K_M`** / `IQ2_M` | 7,95 / 4,58 / 2,74 GiB | — | — | — | 26,42 / **31,12** / 29,08 | 1.223,2 / 1.162,5 / 1.059,2 |

> **Destaque de hardware:** a inversão de velocidade **`Q4_K_M > IQ2_M`** na geração autoregressiva (`tg128`) não ocorre apenas na AMD Polaris Vulkan e CPU AVX2 — ela se replicou em **todos os 3 modelos também na NVIDIA Tesla T4 CUDA**.

---

## 2. Resultados Completos do Protocolo Pré-Registrado (500 itens × 3 Modelos = 4.500 avaliações)

Bancada oficial completa: **150 TriviaQA** (Bloco A) + **150 HotpotQA + SQLite FTS5/BM25** (Bloco B1) + **100 GSM8K + Python** (Bloco B2) + **100 Metacognição** (Bloco C: 50 triviais + 50 irrespondíveis).

| Modelo | Quant | Bloco A: Fatos (`R`; $p$) | Bloco B1: HotpotQA (Busca) | Bloco B2: GSM8K (Py) | Ferramentas B1+B2 (`R`; $p$) | Bloco C: Metacog. (Over-call) | Loops | Vazão E2E T4 (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B`** | `Q8_0` | 22,7% (`1,000`) | 36,0% *(91,3%)* | 72,0% *(26,0%)* | 50,4% (`1,000`) | 100,0% *(0,0%)* | 0,8% | 51,29 ± 0,42 |
| **`Qwen2.5-3B`** | `Q4_K_M` | 28,0% (`1,235`; $p=0{,}115$) | 32,7% *(57,3%)* | 66,0% *(17,0%)* | 46,0% (`0,913`; $p=0{,}207$) | 100,0% *(0,0%)* | 3,0% | **65,83 ± 0,56** |
| **`Qwen2.5-3B`** | `IQ2_M` | 14,7% (`0,647`; **$p=0{,}017$**) | 18,7% *(26,0%)* | 66,0% *(6,0%)* | 37,6% (`0,746`; **$p=0{,}0003$**) | 95,0% *(0,0%)* | 2,2% | 59,97 ± 0,36 |
| **`Qwen2.5-7B`** | `Q8_0` | 36,0% (`1,000`) | 44,7% *(98,7%)* | 73,0% *(77,0%)* | 56,0% (`1,000`) | 100,0% *(0,0%)* | 0,6% | 21,89 ± 0,13 |
| **`Qwen2.5-7B`** | **`Q4_K_M`** | 34,7% (`0,963`; $p=0{,}727$) | 46,7% *(98,0%)* | 70,0% *(86,0%)* | **56,0% (`1,000`; $p=1{,}000$)** | 100,0% *(0,0%)* | 0,4% | **27,73 ± 0,14** |
| **`Qwen2.5-7B`** | `IQ2_M` | 25,3% (`0,704`; **$p=0{,}0015$**) | 34,0% *(98,7%)* | 49,0% *(65,0%)* | 40,0% (`0,714`; **$p<0{,}0001$**) | 100,0% *(0,0%)* | 0,2% | 26,45 ± 0,19 |
| **`Meta-Llama-3.1-8B`** | `Q8_0` | **77,3%** (`1,000`) | 37,3% *(86,0%)* | 55,0% *(56,0%)* | 44,4% (`1,000`) | 100,0% *(0,0%)* | 8,0% | 21,39 ± 0,08 |
| **`Meta-Llama-3.1-8B`** | **`Q4_K_M`** | 72,7% (`0,940`; $p=0{,}118$) | 42,0% *(87,3%)* | 58,0% *(24,0%)* | **48,4% (`1,090`; $p=0{,}295$)** | 100,0% *(0,0%)* | 6,6% | **26,43 ± 0,14** |
| **`Meta-Llama-3.1-8B`** | **`IQ2_M`** | **42,0% (`0,543`; $p<0{,}0001$)** | 32,0% *(77,3%)* | 61,0% *(18,0%)* | **43,6% (`0,982`; $p=0{,}906$)** | 100,0% *(0,0%)* | 9,6% | 26,00 ± 0,16 |

### Validação Cruzada de Backend: AMD RX 580 (Vulkan) vs. NVIDIA T4 (CUDA) — 200 itens comuns (`Qwen2.5-7B-Instruct`)

| Quantização | Acurácia Global RX 580 (Vulkan) | Acurácia Global T4 (CUDA) | Concordância Exata Item-a-Item | $p_{\text{McNemar}}$ | Vazão E2E RX 580 (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0`** | 67,5% | 68,0% | **96,5%** | `1,0000` | 5,55 ± 0,24 |
| **`Q4_K_M`** | 65,5% | 65,5% | **96,0%** | `1,0000` | **10,44 ± 0,40 (1,88×)** |
| **`IQ2_M`** | 55,5% | 54,5% | **94,0%** | `0,7744` | 7,69 ± 0,31 |

---

## 3. Achados Centrais

1. **H1 confirmada com folga no `Meta-Llama-3.1-8B-Instruct` (+43,9 pp):** sob 2 bits (`IQ2_M`), fatos puros caem quase pela metade (`77,3% → 42,0%`, $R = 0{,}543$, $p < 0{,}0001$), enquanto ferramentas retêm **98,2%** ($R = 0{,}982$, $p = 0{,}906$; dissociação $+43{,}89\text{ pp}$, IC 95% Bootstrap $[+26{,}76; +62{,}56\text{ pp}]$). A magnitude da dissociação depende da carga factual inicial de cada família (`77,3%` no Llama-8B vs. `36,0%` no Qwen-7B e `22,7%` no Qwen-3B).
2. **`Q4_K_M` domina a fronteira de Pareto em todas as arquiteturas e hardwares:** em $N=500$, `Q4_K_M` iguala `Q8_0` em ferramentas no `Qwen2.5-7B` ($R = 1{,}000$, $p = 1{,}000$) e chega a $R = 1{,}090$ no `Llama-3.1-8B` ($p = 0{,}295$), elimina o *VRAM cliff* de 8 GB na RX 580 (`5,81×` em `tg128`, `1,88×` E2E) e supera `IQ2_M` em velocidade tanto em RX 580 Vulkan e CPU AVX2 quanto na NVIDIA T4 CUDA.
3. **Metacognição preservada (0% *over-calling*) e descoberta de *under-calling* em 3B:** diferentemente da poda estrutural (Andrade, 2026a), nenhuma das 9 combinações exibiu *over-calling* (0,0% em todas). Em contrapartida, `Qwen2.5-3B` apresentou colapso de **sub-acionamento (*under-calling*)** de busca sob quantização (`91,3% → 57,3% → 26,0%`), enquanto `Meta-Llama-3.1-8B` exibiu taxa de loops estruturalmente maior (`6,6%`–`9,6%`) que a família `Qwen2.5` (`0,2%`–`3,0%`).

---

## 4. Figuras Experimentais (300 DPI)

### Dissociação Multi-Modelo: Memória Paramétrica vs. Ferramentas ($N = 500$)
![Dissociação Multi-Modelo](results/oficial_500_multimodelo_t4/fig1_multimodelo_dissociacao_500.png)

### Dinâmica de Ferramentas (*Under-calling*) e Patologias por Arquitetura
![Patologias e Under-calling](results/oficial_500_multimodelo_t4/fig2_patologias_multimodelo_500.png)

### Eficiência em Hardware Real: Fronteira de Pareto (RX 580) e Inversão `Q4_K_M > IQ2_M` (T4 CUDA)
![Hardware RX 580 vs T4 CUDA](results/oficial_500_multimodelo_t4/fig3_hardware_rx580_vs_t4.png)

---

## 5. Como Reproduzir

### A) Local (Windows / AMD RX 580 Vulkan ou CPU AVX2)
```powershell
pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\setup_llamacpp_vulkan.ps1
powershell -ExecutionPolicy Bypass -File .\download_models.ps1 -Pack qwen7b
python src\prepare_datasets.py --mode full-api
powershell -ExecutionPolicy Bypass -File .\run_experiment_suite.ps1 -ModelPrefix Qwen2.5-7B-Instruct -Backend rx580_vulkan -DatasetDir data\full -OutDir results\oficial_200_qwen7b -LimitPerBlock 50
```

### B) Bateria Completa Multi-Modelo (`N = 500 × 3 modelos` em GPU CUDA / Google Colab)
- Abra [`notebooks/experimento_completo_500_colab.ipynb`](notebooks/experimento_completo_500_colab.ipynb) no Google Colab (GPU T4), execute todas as células e reprocesse localmente com:
```powershell
python src\analyze_multimodelo.py
```

---

## 6. Autoria

- **Luiz Gabriel de Andrade Souza** ([@PrK071](https://github.com/PrK071)) — FATEC Rubens Lara (Santos, SP) · `luiz.souza16@aluno.cps.sp.gov.br`
- **Pedro Henrique Teixeira Alves** ([@kyl8](https://github.com/kyl8)) — FATEC Rubens Lara (Santos, SP) · `pedro.alves11@aluno.cps.sp.gov.br`
- **Vagner dos Santos Macedo** *(Orientador)* — FATEC Rubens Lara (Santos, SP) · `vagner.macedo@cps.sp.gov.br`

