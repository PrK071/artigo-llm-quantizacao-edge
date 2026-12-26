# Entre Memória Paramétrica e Raciocínio Sob Restrição de Hardware: Quantização Extrema, Ferramentas e Metacognição em LLMs Locais (CPU vs. GPU Não-CUDA)

Repositório oficial do *harness* experimental determinístico, protocolo pré-registrado e medições em hardware real (**Intel Core i5-7400 AVX2 + 16 GB RAM + AMD Radeon RX 580 2048SP 8 GB via Vulkan**, sem CUDA/ROCm) avaliando a dissociação entre **memória paramétrica**, **raciocínio com ferramentas locais (SQLite FTS5/BM25 + sandbox Python)** e **calibração metacognitiva** sob quantização de 8, 4 e 2 bits.

> **Periódico-alvo:** Revista Datapoint (`eISSN 3086-433X`) — Fatec Baixada Santista (Rubens Lara).

---

## Benchmark de Hardware Real — AMD Radeon RX 580 2048SP (7,23 GiB VRAM livres, `llama.cpp b13718` Vulkan)

| Modelo (`Qwen2.5-7B-Instruct`, 7,62B) | Tamanho | `ngl` | `pp512` (tok/s) | `tg128` (tok/s) | Ganho `tg128` vs. `Q8_0` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0`** *(VRAM cliff — offload parcial)* | 7,54 GiB | 22 | 52,42 ± 14,00 | **2,80 ± 0,13** | 1,00× |
| **`Q4_K_M`** *(100% VRAM)* | 4,36 GiB | 99 | 84,55 ± 0,66 | **16,26 ± 0,95** | **5,81×** |
| **`IQ2_M`** *(100% VRAM)* | 2,58 GiB | 99 | **93,42 ± 1,26** | **13,37 ± 0,16** | **4,78×** |

### Achado Microarquitetural (AMD Polaris `int dot: 0`, sem *matrix cores*)
- Ao cruzar o limite real de **7.402 MiB livres** de VRAM da RX 580 2048SP, `Q8_0` colapsa para **2,80 tok/s** em geração (`tg128`).
- `Q4_K_M` cabe integralmente na VRAM e entrega **5,81× mais vazão** que `Q8_0` — sendo inclusive **21,6% mais rápido que `IQ2_M`** na decodificação autoregressiva (mesmo lendo 69% mais bytes!), pois a descompactação dos *codebooks* não-lineares `IQ2` cobra custo extra de ALU shader em GPUs legadas sem instruções nativas de produto escalar inteiro.

---

## Estrutura do Repositório

```text
.
├── config/protocolo_preregistro.json   # Hipóteses H1-H3, hardware e parâmetros congelados
├── setup_llamacpp_vulkan.ps1           # Download oficial llama.cpp Vulkan x64 + detecção RX 580
├── download_models.ps1                 # Download resumível dos GGUFs (Q8_0, Q4_K_M, IQ2_M) + SHA-256
├── run_experiment_suite.ps1            # Orquestrador completo (llama-server + runner + analyze)
├── models/MODELS_SHA256.json           # Manifesto criptográfico dos pesos testados
├── data/full/DATASET_MANIFEST.json     # Manifesto da bancada oficial (500 itens pareados)
├── results/hardware_bench_qwen7b/      # Medições reais do llama-bench na RX 580 2048SP
└── src/
    ├── prepare_datasets.py             # Constrói blocos TriviaQA/HotpotQA/GSM8K/Metacog + SQLite FTS5
    ├── tools.py                        # Busca BM25 local + sandbox Python isolado + parser de tags
    ├── telemetry.py                    # Telemetria Win32 64-bit (Working Set) + detector de loops
    ├── runner.py                       # Harness determinístico (temp=0, seed=42) c/ resume por ID
    └── analyze.py                      # Teste exato de McNemar, Bootstrap 10.000x e gráficos 300 DPI
```

## Como Reproduzir (Windows / PowerShell)

```powershell
# 1. Instalar dependências Python
pip install -r requirements.txt

# 2. Baixar llama.cpp Vulkan oficial (sem precisar compilar)
powershell -ExecutionPolicy Bypass -File .\setup_llamacpp_vulkan.ps1

# 3. Baixar os pesos Qwen2.5-7B-Instruct (IQ2_M, Q4_K_M, Q8_0) com verificação SHA-256
powershell -ExecutionPolicy Bypass -File .\download_models.ps1 -Pack qwen7b

# 4. Construir bancada oficial (500 itens + 1.491 documentos Wikipedia em SQLite FTS5)
python src\prepare_datasets.py --mode full-api

# 5. Executar bateria pareada (ex.: 50 itens por bloco = 200 itens estratificados)
powershell -ExecutionPolicy Bypass -File .\run_experiment_suite.ps1 -ModelPrefix Qwen2.5-7B-Instruct -Backend rx580_vulkan -DatasetDir data\full -OutDir results\oficial_200_qwen7b -LimitPerBlock 50
```
