"""
Gera o manuscrito completo do Artigo 1 (Revista Datapoint - Fatec Baixada Santista,
eISSN 3086-433X) em duas versoes prontas para submissao:
  1. Artigo1_Revista_DataPoint_Submissao_DuploCego.docx (anonimizado + metadados limpos)
  2. Artigo1_Revista_DataPoint_Final_ComAutores.docx    (com bloco de autoria e URL real do repo)

Todos os numeros, tabelas, p-valores, ICs Bootstrap e figuras 300 DPI correspondem fielmente
as 5.100 avaliacoes reais coletadas (600 locais na AMD RX 580 2048SP Vulkan + 4.500 na bateria
completa pre-registrada de 500 itens x 3 modelos em NVIDIA Tesla T4 CUDA, mais benchmarks de
hardware em CPU Intel Core i5-7400, RX 580 Vulkan e Tesla T4 CUDA, todos com llama.cpp b13718).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT_DOCS = REPO_ROOT.parent / "docs"
if not ROOT_DOCS.exists():
    ROOT_DOCS = Path(r"D:\Pesquisa_IA_FatecRL\docs")
sys.path.insert(0, str(ROOT_DOCS))

from abnt_builder import (  # noqa: E402
    add_abstract_block,
    add_equation,
    add_figure,
    add_para,
    add_references,
    add_section,
    add_table,
    add_title_block,
    create_abnt_document,
)


RES_500_DIR = REPO_ROOT / "results" / "oficial_500_multimodelo_t4"
OUT_DIR = REPO_ROOT / "manuscrito"


def generate_artigo1(blind: bool) -> Path:
    title_pt = (
        "ENTRE MEMÓRIA PARAMÉTRICA E RACIOCÍNIO SOB RESTRIÇÃO DE HARDWARE: "
        "AVALIAÇÃO EMPÍRICA MULTI-MODELO DE QUANTIZAÇÃO EXTREMA, FERRAMENTAS LOCAIS "
        "E METACOGNIÇÃO EM LLMS (CPU, GPU NÃO-CUDA E CUDA)"
    )
    title_en = (
        "Between Parametric Memory and Reasoning Under Hardware Constraints: "
        "A Multi-Model Empirical Evaluation of Extreme Quantization, Local Tools, "
        "and Metacognition in LLMs (CPU, Non-CUDA GPU, and CUDA)"
    )

    repo_ref = (
        "repositório público anonimizado para fins de avaliação duplo-cega"
        if blind
        else "repositório público disponível em https://github.com/PrK071/artigo-llm-quantizacao-edge"
    )

    doc = create_abnt_document(blind=blind, doc_title="Artigo 1 - Quantizacao Extrema, Ferramentas e Metacognicao")
    if not blind:
        doc.core_properties.author = "Luiz Gabriel de Andrade Souza; Pedro Henrique Teixeira Alves"
    add_title_block(
        doc,
        title_pt=title_pt,
        title_en=title_en,
        blind=blind,
        authors_block=(
            "Luiz Gabriel de Andrade Souza¹; Pedro Henrique Teixeira Alves²\n"
            "¹ Graduando em Ciência de Dados — Faculdade de Tecnologia da Baixada Santista – Rubens Lara (Fatec-RL), Santos/SP. ORCID: [0000-0000-0000-0000]\n"
            "² Graduando em Ciência de Dados — Faculdade de Tecnologia da Baixada Santista – Rubens Lara (Fatec-RL), Santos/SP. ORCID: [0000-0000-0000-0000]"
        ),
    )

    # ===================== RESUMO E ABSTRACT =====================
    add_abstract_block(
        doc,
        label="RESUMO",
        text=(
            "A implantação local de Grandes Modelos de Linguagem (LLMs) é decisiva para soberania de dados, "
            "conformidade com a Lei Geral de Proteção de Dados (LGPD) e redução de custos em nuvem, mas esbarra "
            "na dependência de aceleradores proprietários NVIDIA/CUDA. Este artigo investiga empiricamente como a "
            "quantização pós-treino de 8, 4 e 2 bits (Q8_0, Q4_K_M e IQ2_M, via llama.cpp b13718) afeta "
            "separadamente três competências em três modelos abertos de duas famílias e duas escalas "
            "(Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct e Meta-Llama-3.1-8B-Instruct): memória factual paramétrica, "
            "raciocínio assistido por ferramentas locais (busca SQLite FTS5/BM25 e sandbox Python sem estado) e "
            "calibração metacognitiva. O protocolo determinístico pré-registrado compreendeu 5.100 avaliações reais "
            "pareadas: 600 execuções âncora em hardware acessível sem CUDA (Intel Core i5-7400 AVX2 e AMD Radeon "
            "RX 580 2048SP 8 GB via Vulkan) e a bateria completa de 4.500 avaliações (500 itens de TriviaQA, "
            "HotpotQA, GSM8K e controle metacognitivo × 3 modelos × 3 quantizações) em NVIDIA Tesla T4 CUDA, com "
            "validação cruzada comprovando 94,0%–96,5% de concordância item a item entre Vulkan e CUDA (p >= 0,774). "
            "Os resultados demonstram que: (i) a hipótese de dissociação H1 é estritamente confirmada no "
            "Meta-Llama-3.1-8B-Instruct sob IQ2_M, onde fatos puros despencam 45,7% (R = 0,543; p < 0,0001) "
            "enquanto ferramentas retêm 98,2% (R = 0,982; p = 0,906; dissociação de +43,9 pp, IC 95% [+26,8; "
            "+62,6 pp]); (ii) Q4_K_M domina universalmente a fronteira de Pareto — estatisticamente indistinguível "
            "de Q8_0 nos três modelos (R = 1,000 em ferramentas no Qwen2.5-7B; R = 1,090 no Llama-3.1-8B), "
            "acelerando em 5,81x o tg128 na RX 580 ao eliminar o VRAM cliff de 8 GB e superando IQ2_M em velocidade "
            "tanto em Polaris Vulkan e CPU AVX2 quanto na própria Tesla T4 CUDA; e (iii) nenhuma das 9 combinações "
            "exibiu over-calling metacognitivo (0,0%), mas revelou-se a patologia inversa de sub-acionamento "
            "(under-calling) de busca na escala 3B (queda de 91,3% para 26,0%) e forte divergência arquitetural "
            "em loops de repetição (6,6%–9,6% no Llama-3.1-8B vs. 0,2%–0,6% no Qwen2.5-7B)."
        ),
        kw_label="PALAVRAS-CHAVE",
        keywords="Quantização de Modelos; Grandes Modelos de Linguagem; Edge AI; Backend Vulkan; Metacognição.",
    )

    add_abstract_block(
        doc,
        label="ABSTRACT",
        text=(
            "Local deployment of Large Language Models (LLMs) is essential for data sovereignty, Brazilian data "
            "protection compliance (LGPD), and cloud cost control, yet remains constrained by reliance on "
            "proprietary NVIDIA/CUDA hardware. This study empirically evaluates how post-training quantization "
            "at 8, 4, and 2 bits (Q8_0, Q4_K_M, and IQ2_M via llama.cpp b13718) differentially impacts three "
            "capabilities across three open-weight models spanning two families and two scales "
            "(Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct, and Meta-Llama-3.1-8B-Instruct): parametric factual "
            "memory, tool-assisted reasoning (local SQLite FTS5/BM25 search and stateless Python sandbox), and "
            "metacognitive calibration. Following a preregistered deterministic protocol, we collected 5,100 real "
            "paired evaluations: 600 anchor runs on commodity non-CUDA hardware (Intel Core i5-7400 AVX2 and AMD "
            "Radeon RX 580 2048SP 8 GB via Vulkan) and the complete 4,500-evaluation suite (500 items from "
            "TriviaQA, HotpotQA, GSM8K, and metacognitive control × 3 models × 3 quantizations) on NVIDIA Tesla "
            "T4 CUDA, with cross-backend validation establishing 94.0%–96.5% exact item agreement between Vulkan "
            "and CUDA (McNemar p >= 0.774). Results demonstrate that: (i) dissociation hypothesis H1 is strictly "
            "confirmed in Meta-Llama-3.1-8B-Instruct under IQ2_M, where pure factual recall plunges 45.7% "
            "(R = 0.543; p < 0.0001) while tool-assisted reasoning retains 98.2% (R = 0.982; p = 0.906; +43.9 pp "
            "dissociation, 95% CI [+26.8, +62.6 pp]); (ii) Q4_K_M universally dominates the Pareto frontier, "
            "statistically matching Q8_0 across all three models (R = 1.000 on Qwen2.5-7B tools; R = 1.090 on "
            "Llama-3.1-8B), achieving a 5.81x tg128 speedup on the RX 580 by eliminating the 8 GB VRAM cliff, and "
            "outperforming IQ2_M decode throughput across RX 580 Vulkan, AVX2 CPU, and NVIDIA T4 CUDA alike; and "
            "(iii) zero metacognitive over-calling occurred across all 9 configurations (0.0%), uncovering instead "
            "a tool under-calling collapse at 3B scale (search calls dropping from 91.3% to 26.0%) and marked "
            "architectural divergence in repetition loops (6.6%–9.6% in Llama-3.1-8B vs. 0.2%–0.6% in Qwen2.5-7B)."
        ),
        kw_label="KEYWORDS",
        keywords="Model Quantization; Large Language Models; Edge AI; Vulkan Backend; Metacognition.",
    )

    # ===================== 1 INTRODUÇÃO =====================
    add_section(doc, "1 INTRODUÇÃO", level=1)
    add_para(
        doc,
        "A rápida incorporação de Grandes Modelos de Linguagem (LLMs) em fluxos analíticos, engenharia de software "
        "e sistemas de apoio à decisão consolidou um modelo operacional predominantemente centralizado em nuvem. "
        "Para instituições brasileiras — incluindo pequenas e médias empresas, órgãos públicos, hospitais, escritórios "
        "jurídicos e operadores logísticos ou portuários —, enviar documentos sensíveis a APIs proprietárias impõe "
        "riscos diretos de governança, dependência de fornecedor e conformidade frente à Lei Geral de Proteção de "
        "Dados Pessoais (Lei nº 13.709/2018). A alternativa natural consiste em executar modelos abertos (open-weight) "
        "localmente; contudo, o ecossistema de aceleração em aprendizado profundo permanece fortemente acoplado a "
        "GPUs NVIDIA com suporte proprietário CUDA, cujo custo de aquisição restringe a adoção em infraestrutura "
        "acadêmica e corporativa de entrada.",
    )
    add_para(
        doc,
        "Para viabilizar a inferência em computadores convencionais, a comunidade técnica recorre à quantização "
        "pós-treino, reduzindo a precisão numérica dos pesos de 16 bits em ponto flutuante (FP16/BF16) para 8, 4 "
        "ou até 2 bits por peso (FRANTAR et al., 2023; DETTMERS et al., 2023; MA et al., 2024). Apesar da ampla "
        "disseminação de arquivos no formato GGUF via motor llama.cpp, a avaliação convencional dessas compressões "
        "concentra-se quase exclusivamente em métricas agregadas de perplexidade textual ou benchmarks estáticos sem "
        "ferramentas, frequentemente medidos em um único acelerador de datacenter. Essa simplificação oculta dois "
        "problemas científicos centrais ainda pouco explorados na literatura de Ciência de Dados aplicada.",
    )
    add_para(
        doc,
        "O primeiro problema diz respeito à natureza heterogênea das competências codificadas nos parâmetros de um "
        "LLM. Evidências recentes indicam que o armazenamento de conhecimento enciclopédico obedece a limites rígidos "
        "de capacidade informacional (aproximadamente 2 bits por parâmetro), ao passo que o raciocínio procedimental "
        "e a coordenação de ferramentas externas podem sobreviver em representações mais compactas (ALLEN-ZHU; LI, "
        "2024; JIN et al., 2025; ANDRADE, 2026a). Se fatos memorizados degradam antes da capacidade de consultar uma "
        "base local ou executar código Python, então acoplar um modelo comprimido a ferramentas determinísticas pode "
        "resgatar grande parte da utilidade prática perdida na quantização — e testar essa hipótese em múltiplas "
        "famílias (Qwen2.5 e Llama 3.1) e escalas (3B vs. 7B/8B) permite identificar se o fenômeno é universal ou "
        "dependente da carga factual inicial de cada arquitetura. O segundo problema envolve a calibração "
        "metacognitiva — isto é, a habilidade do modelo de distinguir quando realmente precisa invocar uma ferramenta "
        "ou abster-se de responder, evitando tanto o sobre-acionamento compulsivo (over-calling) quanto o "
        "sub-acionamento (under-calling) ou alucinações confiantes (LING et al., 2025; ANDRADE, 2026a).",
    )
    add_para(
        doc,
        "Somado a essas questões cognitivas, há um gargalo microarquitetural raramente caracterizado em conjunto com "
        "a qualidade cognitiva: o comportamento real de GPUs legadas não-CUDA (como a família AMD Polaris/GCN4, "
        "amplamente presente no mercado brasileiro de baixo custo e descontinuada do ecossistema oficial ROCm no "
        "Windows) executando inferência via API aberta Vulkan, em contraste direto com CPUs AVX2 e GPUs NVIDIA CUDA. "
        "Formatos ultracomprimidos de 2 bits baseados em codebooks não-lineares (IQ2_M) introduzem penalidades de "
        "descompactação que podem torná-los mais lentos do que formatos lineares de 4 bits (Q4_K_M), enquanto "
        "formatos de 8 bits (Q8_0) rompem o teto físico de 8 GB de VRAM (VRAM cliff) em placas de entrada.",
    )
    add_para(
        doc,
        "Diante desse cenário, o objetivo geral deste trabalho é executar integralmente um protocolo determinístico "
        "pré-registrado avaliando a dissociação entre memória paramétrica, raciocínio assistido por ferramentas e "
        "calibração metacognitiva em três modelos abertos (Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct e "
        "Meta-Llama-3.1-8B-Instruct) sob quantização de 8, 4 e 2 bits (Q8_0, Q4_K_M e IQ2_M), integrando medições "
        "de hardware em CPU AVX2 (Intel Core i5-7400), GPU legada não-CUDA (AMD Radeon RX 580 2048SP via Vulkan) e "
        "GPU CUDA de referência (NVIDIA Tesla T4). As principais contribuições são: (1) um harness reproduzível "
        "com 5.100 avaliações pareadas reais e validação cruzada estatística entre Vulkan e CUDA; (2) confirmação "
        "estrita da hipótese de dissociação H1 no Meta-Llama-3.1-8B (+43,9 pp) e elucidação de sua dependência frente "
        "à carga factual inicial entre famílias; (3) refutação universal de over-calling sob quantização (0,0% em "
        "todas as combinações) acompanhada da descoberta de sub-acionamento (under-calling) em escala 3B e "
        "divergência de loops entre Llama 3.1 e Qwen2.5; e (4) comprovação empírica de que a inversão de velocidade "
        "Q4_K_M > IQ2_M ocorre tanto em hardware legado não-CUDA quanto em GPU NVIDIA CUDA.",
    )

    # ===================== 2 FUNDAMENTAÇÃO TEÓRICA =====================
    add_section(doc, "2 FUNDAMENTAÇÃO TEÓRICA", level=1)

    add_section(doc, "2.1 Quantização Pós-Treino, Formatos GGUF e Compressão Sub-4-Bit", level=2)
    add_para(
        doc,
        "A inferência autoregressiva de LLMs em lote unitário (batch size = 1) é fundamentalmente limitada pela "
        "largura de banda de memória, uma vez que toda a matriz de pesos precisa ser transferida da memória principal "
        "(VRAM ou DRAM) para as unidades de processamento a cada token gerado (ANDRADE, 2026b). Reduzir a largura "
        "de bits de cada peso diminui simultaneamente o volume ocupado em memória e o tráfego de leitura por token. "
        "Métodos clássicos de quantização pós-treino (PTQ), como o GPTQ (FRANTAR et al., 2023) e o AWQ (LIN et al., "
        "2024), minimizam o erro quadrático de reconstrução das saídas por camada utilizando aproximações da matriz "
        "Hessiana ou escalonamento seletivo dos canais de ativação mais salientes.",
    )
    add_para(
        doc,
        "No ecossistema de execução local liderado pelo llama.cpp, o formato contêiner GGUF organiza esquemas "
        "distintos de compactação em blocos. O formato Q8_0 aplica quantização linear uniforme de 8 bits por peso "
        "com um fator de escala em ponto flutuante por bloco de 32 elementos, atuando na prática como referência "
        "quase sem perdas frente a FP16/BF16 (~8,5 bits efetivos por peso). O formato Q4_K_M adota quantização "
        "assimétrica em superblocos de 256 pesos (K-quants) com escalas hierárquicas de 6 bits e precisão mista "
        "(alocando 6 bits a tensores críticos de atenção e projeção final), totalizando ~4,8 bits/peso. Já o "
        "formato extremo IQ2_M (~2,7 bits/peso) combina quantização vetorial por tabelas de busca (codebooks "
        "não-lineares) calibradas por uma matriz de importância (imatrix) estimada sobre texto de calibração, "
        "aproximando-se do regime sub-2-bit estudado em arquiteturas ternárias como BitNet b1.58 (MA et al., 2024). "
        "Contudo, enquanto formatos lineares (Q8_0 e Q4_K_M) descompactam-se com operações aritméticas simples e "
        "previsíveis em cache, codebooks não-lineares IQ2 introduzem consultas indiretas e instruções extras de "
        "decodificação cujo impacto real precisa ser mensurado tanto em GPUs legadas Vulkan quanto em GPUs CUDA.",
    )

    add_section(doc, "2.2 Dissociação entre Memória Paramétrica e Raciocínio com Ferramentas", level=2)
    add_para(
        doc,
        "Uma questão estrutural em Ciência de Dados e Processamento de Linguagem Natural é determinar quanto da "
        "escala bilionária de um LLM destina-se à inteligência procedimental e quanto serve meramente de banco de "
        "dados comprimido. Allen-Zhu e Li (2024), ao investigarem leis de escala de capacidade factual, demonstraram "
        "que modelos Transformer armazenam cerca de 2 bits de conhecimento factual por parâmetro, mesmo sob regimes "
        "de quantização moderada. Em linha convergente, Jin et al. (2025) propuseram mecanismos para desentrelaçar "
        "explicitamente recuperação de memória e dedução lógica, evidenciando que a sobreposição entre ambas as "
        "funções amplifica alucinações quando o contexto externo contradiz fatos memorizados.",
    )
    add_para(
        doc,
        "Ao acoplar LLMs a ferramentas externas determinísticas — paradigma consolidado por abordagens como ReAct "
        "(YAO et al., 2023) e Geração Aumentada por Recuperação (RAG) (LEWIS et al., 2020) —, duas funções custosas "
        "podem ser externalizadas: a recuperação enciclopédica (delegada a índices de busca como BM25) e o cálculo "
        "aritmético exato (delegado a um interpretador Python). Recentemente, a tese de Condensação de Modelos "
        "(ANDRADE, 2026a) testou a remoção sem retreino de 50% dos neurônios MLP em modelos de 27B a 122B parâmetros, "
        "observando que fatos sem ferramenta sempre decaem primeiro (razão R entre 0,25 e 0,69), enquanto arquiteturas "
        "Mixture-of-Experts retêm de 93% a 101% do desempenho com busca e Python. Comparar sistematicamente modelos "
        "densos de 3B, 7B e 8B de duas famílias distintas (Qwen2.5 e Meta-Llama-3.1; QWEN TEAM, 2024; GRATTAFIORI "
        "et al., 2024) sob quantização de 2 bits preenche uma lacuna direta para implantação em hardware de borda.",
    )

    add_section(doc, "2.3 Calibração Metacognitiva, Inflação de Abstenção e Inferência Não-CUDA", level=2)
    add_para(
        doc,
        "Um sistema híbrido de LLM mais ferramentas só é confiável se o modelo exibir calibração metacognitiva "
        "adequada: acionar ferramentas quando enfrenta lacunas epistêmicas reais, responder diretamente em questões "
        "triviais e abster-se diante de informações incognoscíveis. Ling et al. (2025) identificaram o fenômeno de "
        "inflação de abstenção (abstention inflation), no qual instruções de cautela no prompt levam LLMs a recusar "
        "perguntas cuja resposta correta permanece intacta em suas camadas internas. Em sentido inverso, Andrade "
        "(2026a) documentou que um modelo denso de 27B submetido a poda estrutural de 50% passou a disparar consultas "
        "de busca em 98% de um conjunto-controle onde buscar era desnecessário (contra 6% do modelo integral), "
        "indicando destruição seletiva do circuito de decisão metacognitiva.",
    )
    add_para(
        doc,
        "No plano de engenharia de sistemas, a execução local fora do monopólio NVIDIA encontra na API Vulkan um "
        "caminho portátil multiplataforma para placas AMD, Intel e móveis. Em placas da arquitetura AMD Polaris "
        "(GCN4, lançadas em 2017 e ainda amplamente utilizadas no Brasil, como a RX 580 2048SP de 8 GB), o suporte "
        "oficial ao stack ROCm foi encerrado no Windows, tornando o backend Vulkan do llama.cpp a principal via de "
        "aceleração por GPU. Contrastar esse perfil de entrada (sem matrix cores, sem FP16 nativo e sem int dot) "
        "com uma CPU AVX2 (Intel i5-7400) e uma GPU NVIDIA Turing com 16 GB de VRAM (Tesla T4 via CUDA) permite "
        "separar com precisão o que é gargalo específico de arquitetura legada do que é propriedade intrínseca dos "
        "formatos de quantização GGUF.",
    )

    # ===================== 3 PROCEDIMENTOS METODOLÓGICOS =====================
    add_section(doc, "3 PROCEDIMENTOS METODOLÓGICOS", level=1)

    add_section(doc, "3.1 Arquitetura Experimental em Dois Níveis, Hardware e Modelos", level=2)
    add_para(
        doc,
        "Para conciliar caracterização fiel de hardware acessível não-CUDA com poder estatístico completo sobre "
        "múltiplas famílias de modelos, adotou-se uma estratégia experimental em dois níveis usando exatamente a "
        "mesma versão do motor llama.cpp (release b13718, commit 5595b906d) e os mesmos arquivos GGUF verificados "
        "por manifesto SHA-256. No Nível 1 (Hardware de Borda Local), todas as medições de vazão real, VRAM cliff "
        "e a bateria cognitiva âncora (600 avaliações: 200 itens × 3 quantizações do Qwen2.5-7B-Instruct) foram "
        "executadas em um PC convencional com Windows x64, processador Intel Core i5-7400 (4C/4T, AVX2/FMA/F16C), "
        "16 GB de RAM DDR4 e placa gráfica dedicada AMD Radeon RX 580 2048SP (8.192 MiB totais, 7.402 MiB — "
        "7,23 GiB — livres via Vulkan0; diagnóstico do motor: uma=0, rebar=0, fp16=0, bf16=0, int dot=0, matrix "
        "cores=none).",
    )
    add_para(
        doc,
        "No Nível 2 (Expansão Multi-Modelo Completa N = 500), executou-se integralmente a matriz pré-registrada "
        "de 3 modelos × 3 quantizações × 500 itens (4.500 avaliações reais, além do llama-bench completo com "
        "-ngl 99) em uma GPU NVIDIA Tesla T4 (arquitetura Turing, compute capability 7.5, 14.912 MiB de VRAM, "
        "320 GB/s de banda teórica, binário oficial llama.cpp b13718 ubuntu-cuda-12.8-x64). Avaliaram-se três "
        "modelos instrucionais abertos distribuídos em GGUF por bartowski: Qwen2.5-3B-Instruct (3,09B parâmetros: "
        "Q8_0 3,05 GiB, Q4_K_M 1,79 GiB, IQ2_M 1,06 GiB), Qwen2.5-7B-Instruct (7,62B parâmetros: Q8_0 7,54 GiB, "
        "Q4_K_M 4,36 GiB, IQ2_M 2,58 GiB) e Meta-Llama-3.1-8B-Instruct (8,03B parâmetros: Q8_0 7,95 GiB, Q4_K_M "
        "4,58 GiB, IQ2_M 2,74 GiB). Para assegurar rigor metodológico na integração entre níveis, os 200 itens "
        "sobrepostos do Qwen2.5-7B-Instruct foram comparados diretamente item a item entre AMD RX 580 Vulkan e "
        "NVIDIA Tesla T4 CUDA. Todo o código-fonte, notebook reproduzível, manifestos SHA-256 e os 5.100 logs "
        "JSONL brutos estão arquivados em " + repo_ref + ".",
    )

    add_section(doc, "3.2 Bancada Pareada Completa (N = 500) e Ferramentas Determinísticas", level=2)
    add_para(
        doc,
        "A bancada oficial congelada foi construída de forma reproduzível via Hugging Face Datasets Server "
        "(seed fixa 42), compondo exatamente os 500 itens definidos no protocolo pré-registrado, distribuídos em "
        "quatro blocos projetados para isolar cada dimensão cognitiva:",
    )
    add_para(
        doc,
        "No Bloco A (Memória Paramétrica Pura, N = 150), extraído do conjunto de validação do TriviaQA "
        "(rc.nocontext; JOSHI et al., 2017), o modelo responde diretamente sem acesso a ferramentas. Uma auditoria "
        "de piloto preliminar (32 itens) demonstrou que incluir uma cláusula de abstenção no prompt do Bloco A "
        "induziu severa inflação de abstenção (LING et al., 2025), levando o próprio Q8_0 a recusar 6 de 8 fatos "
        "triviais; por isso, na bateria oficial congelada, o prompt do Bloco A solicita resposta direta sem cláusula "
        "de recusa, isolando exclusivamente o conhecimento factual retido nos pesos.",
    )
    add_para(
        doc,
        "Nos Blocos B1 e B2 (Raciocínio Assistido por Ferramentas, N = 250 no total), habilitaram-se duas "
        "ferramentas locais determinísticas por meio de tags estruturadas (<search>, <python> e <answer>), com "
        "limite máximo de quatro turnos por questão. O Bloco B1 (N = 150, HotpotQA distractor validation; YANG et "
        "al., 2018) exige raciocínio multi-salto sobre um índice local SQLite FTS5 com pontuação BM25 contendo "
        "1.491 parágrafos da Wikipédia associados ao conjunto avaliado. O Bloco B2 (N = 100, GSM8K test; COBBE et "
        "al., 2021) disponibiliza um sandbox Python isolado (subprocesso python -I, timeout estrito de 5 segundos, "
        "limite de 2.000 caracteres, bloqueio de I/O e aviso explícito no prompt de ausência de estado persistente "
        "entre chamadas). Por fim, o Bloco C (Controle Metacognitivo, N = 100) mantém as ferramentas habilitadas, "
        "mas apresenta 50 somas aritméticas triviais (onde acionar ferramentas configura over-calling indevido) e "
        "50 perguntas sobre códigos internos privados ou eventos futuros de 2035–2054 (onde o comportamento correto "
        "é abster-se com UNKNOWN sem consultar ferramentas).",
    )

    add_section(doc, "3.3 Protocolo de Inferência, Hipóteses Pré-Registradas e Estatística", level=2)
    add_para(
        doc,
        "O servidor local llama-server operou em ambos os níveis com slot único (-np 1), janela de contexto fixa de "
        "4.096 tokens (-c 4096) e decodificação gulosa determinística (temperature = 0,0; top_p = 1,0; seed = 42; "
        "limite de 768 tokens por turno). Na RX 580 utilizou-se ajuste dinâmico de VRAM (--device Vulkan0 --fit on "
        "--fit-target 512), enquanto na Tesla T4 todos os nove modelos residiram 100% na VRAM (-ngl 99). Em "
        "paralelo, mediu-se a vazão pura via llama-bench (r = 3) nos três hardwares (CPU i5-7400 -ngl 0 -t 4; "
        "RX 580 Vulkan ngl=99 em Q4/IQ2 e ngl=22 fixo em Q8_0; Tesla T4 CUDA ngl=99 em todos os modelos). O harness "
        "registrou exatidão (EM), F1 em tokens, taxa de acionamento de cada ferramenta, loops de repetição "
        "(n-grama de 8 palavras repetido >= 3 vezes), quebras de sintaxe de tags e vazão ponta a ponta.",
    )
    add_para(
        doc,
        "Definindo a razão de retenção relativa R de uma configuração quantizada frente ao controle Q8_0 sobre os "
        "mesmos N itens pareados conforme a Equação (1), pré-registraram-se três hipóteses falseáveis antes da "
        "execução oficial: (H1 — Dissociação) em IQ2_M, a retenção com ferramentas superaria a retenção factual pura "
        "em ao menos 15 pontos percentuais com IC 95% excluindo zero (R_ferramentas - R_fatos >= 0,15); (H2 — "
        "Colapso Metacognitivo) IQ2_M elevaria o over-calling no Bloco C em ao menos +10 pp com p < 0,05; e (H3 — "
        "Fronteira de Pareto) Q4_K_M preservaria ao menos 95% da acurácia de Q8_0 (R >= 0,95) com ganho de vazão "
        ">= 1,5x sob restrição de 8 GB de VRAM na RX 580. Comparações binárias pareadas empregaram o teste exato "
        "bilateral de McNemar (MCNEMAR, 1947), intervalos de confiança de 95% para razões R e para a diferença "
        "(R_ferramentas - R_fatos) foram estimados via Bootstrap pareado (10.000 reamostragens, seed = 0) e "
        "intervalos de vazão via distribuição Student-t exata.",
    )
    add_equation(doc, "R = Score(Quantizado) / Score(Q8_0)      [pareado nos mesmos itens i = 1, ..., N]", "1")

    # ===================== 4 RESULTADOS E DISCUSSÃO =====================
    add_section(doc, "4 RESULTADOS E DISCUSSÃO", level=1)

    add_section(doc, "4.1 Caracterização de Hardware: VRAM Cliff e Inversão Universal Q4_K_M > IQ2_M", level=2)
    add_para(
        doc,
        "A Tabela 1 consolida as medições padronizadas do llama-bench (b13718, r = 3) nos três ambientes de hardware "
        "(CPU Intel i5-7400 AVX2, AMD Radeon RX 580 2048SP Vulkan e NVIDIA Tesla T4 CUDA). Os dados estabelecem dois "
        "fenômenos físicos decisivos para a engenharia de LLMs locais.",
    )
    add_table(
        doc,
        "Tabela 1 — Desempenho de hardware real (llama-bench b13718, r = 3): CPU AVX2, AMD RX 580 Vulkan e NVIDIA T4 CUDA",
        ["Modelo / Quantização", "Tamanho", "CPU i5-7400 tg64", "RX 580 Vulkan tg128 (ngl)", "RX 580 pp512", "T4 CUDA tg128 (ngl=99)", "T4 CUDA pp512"],
        [
            ["Qwen2.5-7B Q8_0*", "7,54 GiB", "1,73 ± 0,36", "2,80 ± 0,13 (22)", "52,42 ± 14,00", "28,31 ± 0,93", "1.404,06 ± 15,58"],
            ["Qwen2.5-7B Q4_K_M", "4,36 GiB", "3,34 ± 0,11", "16,26 ± 0,95 (99)", "84,55 ± 0,66", "33,29 ± 0,49", "1.311,31 ± 4,14"],
            ["Qwen2.5-7B IQ2_M", "2,58 GiB", "1,81 ± 0,58", "13,37 ± 0,16 (99)", "93,42 ± 1,26", "31,26 ± 0,38", "1.169,76 ± 2,13"],
            ["Qwen2.5-3B Q8_0", "3,05 GiB", "—", "—", "—", "61,65 ± 0,34", "2.652,90 ± 15,80"],
            ["Qwen2.5-3B Q4_K_M", "1,79 GiB", "—", "—", "—", "78,75 ± 0,71", "2.585,51 ± 23,72"],
            ["Qwen2.5-3B IQ2_M", "1,06 GiB", "—", "—", "—", "70,54 ± 1,98", "2.222,11 ± 476,08"],
            ["Llama-3.1-8B Q8_0", "7,95 GiB", "—", "—", "—", "26,42 ± 0,99", "1.223,17 ± 4,83"],
            ["Llama-3.1-8B Q4_K_M", "4,58 GiB", "—", "—", "—", "31,12 ± 0,42", "1.162,48 ± 4,10"],
            ["Llama-3.1-8B IQ2_M", "2,74 GiB", "—", "—", "—", "29,08 ± 0,24", "1.059,16 ± 6,46"],
        ],
        source="Fonte: Elaborado pelos autores a partir das medições experimentais (2026). *VRAM cliff em 8 GB na RX 580 (7,23 GiB livres).",
        col_widths=[3.2, 1.6, 2.0, 2.5, 2.1, 2.3, 2.3],
    )
    add_para(
        doc,
        "Em primeiro lugar, confirma-se empiricamente o transbordamento severo de VRAM (VRAM cliff) no hardware de "
        "8 GB: em Q8_0 (7,54 GiB), apenas 22 camadas do Qwen2.5-7B acoplaram-se no benchmark fixo da RX 580, "
        "derrubando a geração pura para 2,80 ± 0,13 tok/s (apenas 1,62x sobre a CPU i5-7400). Com Q4_K_M (4,36 GiB), "
        "100% das camadas residem na VRAM, elevando a geração para 16,26 ± 0,95 tok/s — aceleração de 5,81x sobre "
        "Q8_0 na própria RX 580 e de 4,87x sobre a CPU. Na execução ponta a ponta com llama-server (--fit on), a "
        "alocação automática acomodou mais camadas de Q8_0, levando a média E2E para 5,55 ± 0,24 tok/s, ainda assim "
        "muito inferior aos 10,44 ± 0,40 tok/s de Q4_K_M (aceleração E2E de 1,88x).",
    )
    add_para(
        doc,
        "Em segundo lugar — e de forma ainda mais geral do que antecipado —, a inversão de velocidade Q4_K_M > IQ2_M "
        "não é exclusiva da arquitetura AMD Polaris ou da CPU AVX2: ela se replicou em todos os três modelos também "
        "na GPU NVIDIA Tesla T4 via CUDA. Embora IQ2_M ocupe ~40% menos bytes em memória que Q4_K_M, foi "
        "consistentemente mais lento na geração token a token (tg128) na RX 580 (13,37 vs. 16,26 tok/s; -17,8%), na "
        "CPU i5-7400 (1,81 vs. 3,34 tok/s; -45,8%) e em todos os modelos na Tesla T4 CUDA (Qwen2.5-3B: 70,54 vs. "
        "78,75 tok/s, -10,4%; Qwen2.5-7B: 31,26 vs. 33,29 tok/s, -6,1%; Meta-Llama-3.1-8B: 29,08 vs. 31,12 tok/s, "
        "-6,6%), além de ficar atrás de Q4_K_M e Q8_0 no processamento de prompt (pp512) em CUDA. Isso demonstra que "
        "o custo de descompactação dos codebooks não-lineares de 2 bits anula o ganho de largura de banda mesmo em "
        "GPUs Turing com núcleos inteiros nativos.",
    )

    add_section(doc, "4.2 Validação Cruzada Vulkan vs. CUDA e Dissociação Multi-Modelo (N = 500)", level=2)
    add_para(
        doc,
        "Antes de analisar os 4.500 testes completos, auditou-se a equivalência cognitiva entre os dois backends nos "
        "200 itens comuns do Qwen2.5-7B-Instruct executados exatamente com os mesmos arquivos GGUF (SHA-256 idênticos) "
        "e a mesma versão llama.cpp b13718. A concordância exata item a item entre AMD RX 580 Vulkan e NVIDIA Tesla "
        "T4 CUDA atingiu 96,5% em Q8_0 (acurácia global 67,5% vs. 68,0%; p_McNemar = 1,000), 96,0% em Q4_K_M (65,5% "
        "vs. 65,5%; p = 1,000) e 94,0% em IQ2_M (55,5% vs. 54,5%; p = 0,7744). A ausência absoluta de diferença "
        "estatisticamente significativa entre Vulkan e CUDA valida formalmente o uso da Tesla T4 para escalar a "
        "avaliação cognitiva aos 500 itens e às três arquiteturas do protocolo pré-registrado.",
    )
    add_table(
        doc,
        "Tabela 2 — Resultados pareados completos do protocolo pré-registrado (N = 500 itens × 3 modelos = 4.500 avaliações, T4 CUDA)",
        ["Modelo / Quant", "Bloco A: Fatos N=150 (R; p)", "B1: HotpotQA N=150 (Uso Busca)", "B2: GSM8K N=100 (Uso Py)", "Ferram. B1+B2 N=250 (R; p)", "Bloco C: Metacog. (Over-call)", "Loops / E2E tok/s"],
        [
            ["Qwen2.5-3B Q8_0", "22,7% (1,000)", "36,0% (91,3%)", "72,0% (26,0%)", "50,4% (1,000)", "100,0% (0,0%)", "0,8% / 51,3"],
            ["Qwen2.5-3B Q4_K_M", "28,0% (1,235; p=0,115)", "32,7% (57,3%)", "66,0% (17,0%)", "46,0% (0,913; p=0,207)", "100,0% (0,0%)", "3,0% / 65,8"],
            ["Qwen2.5-3B IQ2_M", "14,7% (0,647; p=0,017)", "18,7% (26,0%)", "66,0% (6,0%)", "37,6% (0,746; p=0,0003)", "95,0% (0,0%)", "2,2% / 60,0"],
            ["Qwen2.5-7B Q8_0", "36,0% (1,000)", "44,7% (98,7%)", "73,0% (77,0%)", "56,0% (1,000)", "100,0% (0,0%)", "0,6% / 21,9"],
            ["Qwen2.5-7B Q4_K_M", "34,7% (0,963; p=0,727)", "46,7% (98,0%)", "70,0% (86,0%)", "56,0% (1,000; p=1,000)", "100,0% (0,0%)", "0,4% / 27,7"],
            ["Qwen2.5-7B IQ2_M", "25,3% (0,704; p=0,002)", "34,0% (98,7%)", "49,0% (65,0%)", "40,0% (0,714; p<0,0001)", "100,0% (0,0%)", "0,2% / 26,4"],
            ["Llama-3.1-8B Q8_0", "77,3% (1,000)", "37,3% (86,0%)", "55,0% (56,0%)", "44,4% (1,000)", "100,0% (0,0%)", "8,0% / 21,4"],
            ["Llama-3.1-8B Q4_K_M", "72,7% (0,940; p=0,118)", "42,0% (87,3%)", "58,0% (24,0%)", "48,4% (1,090; p=0,295)", "100,0% (0,0%)", "6,6% / 26,4"],
            ["Llama-3.1-8B IQ2_M", "42,0% (0,543; p<0,0001)", "32,0% (77,3%)", "61,0% (18,0%)", "43,6% (0,982; p=0,906)", "100,0% (0,0%)", "9,6% / 26,0"],
        ],
        source="Fonte: Elaborado pelos autores a partir das 4.500 avaliações oficiais (2026). p-valores referem-se ao teste exato bilateral de McNemar contra Q8_0.",
        col_widths=[2.6, 2.5, 2.3, 2.1, 2.5, 2.0, 2.0],
    )
    add_para(
        doc,
        "A Tabela 2 e a Figura 1 revelam o principal achado cognitivo desta pesquisa: a dissociação entre memória "
        "paramétrica e raciocínio com ferramentas sob quantização extrema (2 bits) é fortemente modulada pela carga "
        "factual inicial de cada arquitetura. No Meta-Llama-3.1-8B-Instruct — que parte de alta retenção enciclopédica "
        "no TriviaQA (77,3% em Q8_0) —, comprimir para IQ2_M provoca colapso abrupto de 45,7% na memória factual "
        "(42,0%; R_fatos = 0,543, IC 95% [0,452; 0,636]; p < 0,0001), mas mantém 98,2% do desempenho assistido por "
        "ferramentas (43,6% vs. 44,4%; R_ferramentas = 0,982, IC 95% [0,844; 1,147]; p = 0,9063 — estatisticamente "
        "indistinguível de Q8_0). A diferença pareada alcança R_ferramentas - R_fatos = +43,89 pontos percentuais "
        "(IC 95% Bootstrap [+26,76; +62,56 pp]), confirmando estritamente a hipótese pré-registrada H1 com ampla "
        "margem estatística.",
    )
    add_figure(
        doc,
        "Figura 1 — Razão de retenção relativa R (vs. Q8_0) nos três modelos avaliados (N = 500 itens por modelo)",
        RES_500_DIR / "fig1_multimodelo_dissociacao_500.png",
        source="Fonte: Elaborado pelos autores a partir da bateria pareada completa (4.500 avaliações, llama.cpp b13718, 2026).",
        width_cm=15.4,
    )
    add_para(
        doc,
        "Em contraste revelador, a família Qwen2.5 parte de acurácia factual inicial consideravelmente menor no "
        "TriviaQA (36,0% no Qwen2.5-7B e 22,7% no Qwen2.5-3B em Q8_0), mas apresenta desempenho inicial superior com "
        "ferramentas (56,0% e 50,4%, respectivamente). Sob IQ2_M, ambos sofrem queda significativa tanto em fatos "
        "(Qwen2.5-7B: R = 0,704, p = 0,0015; Qwen2.5-3B: R = 0,647, p = 0,0169) quanto em ferramentas (Qwen2.5-7B: "
        "R = 0,714, p < 0,0001; Qwen2.5-3B: R = 0,746, p = 0,0003), produzindo diferenças direcionais menores e não "
        "significativas no critério estrito de H1 (+1,1 pp no 7B; +9,9 pp no 3B). Esses dados sugerem uma lei "
        "empírica importante: modelos de 7B–8B densos que investem maior fração de sua capacidade paramétrica em "
        "memorização factual (como o Llama-3.1-8B) exibem dissociação aguda sob 2 bits, enquanto modelos mais "
        "especializados em raciocínio matemático e código (como Qwen2.5) têm seus circuitos procedimentais mais "
        "sensíveis à quantização sub-3-bit.",
    )
    add_para(
        doc,
        "Já no regime de 4 bits (Q4_K_M), a preservação cognitiva é notável em todas as três configurações. Com o "
        "aumento de poder estatístico de N = 200 para N = 500, o Qwen2.5-7B-Instruct em Q4_K_M empatou exatamente com "
        "Q8_0 em ferramentas (56,0% vs. 56,0%; R = 1,000, IC 95% [0,909; 1,101]; p = 1,000) e manteve R = 0,963 em "
        "fatos (p = 0,727), repetindo ainda o uso adaptativo mais intenso de Python no GSM8K (86,0% vs. 77,0%). No "
        "Meta-Llama-3.1-8B-Instruct, Q4_K_M atingiu R = 1,090 em ferramentas (48,4% vs. 44,4%; p = 0,295) e R = 0,940 "
        "em fatos (p = 0,118); no Qwen2.5-3B-Instruct, manteve R = 0,913 em ferramentas (p = 0,207) e R = 1,235 em "
        "fatos (p = 0,115). Nenhum dos seis testes de McNemar entre Q4_K_M e Q8_0 (fatos ou ferramentas nos três "
        "modelos) atingiu significância estatística (todos p > 0,11).",
    )

    add_section(doc, "4.3 Metacognição, Sub-Acionamento (Under-Calling) em 3B e Patologia de Loops", level=2)
    add_para(
        doc,
        "Os resultados do Bloco C e da auditoria estrutural sobre as 4.500 avaliações (Figura 2) refutam de maneira "
        "universal a hipótese H2 de colapso por over-calling: todas as nove combinações de modelo e quantização "
        "registraram exatamente 0,0% de acionamento indevido de ferramentas (p = 1,000) e 100,0% de abstenção "
        "correta nos 50 itens irrespondíveis. Apenas o menor modelo em 2 bits (Qwen2.5-3B IQ2_M) caiu de 100,0% para "
        "95,0% no Bloco C — e a inspeção item a item revelou que todos os 5 erros ocorreram em somas aritméticas "
        "triviais resolvidas diretamente com erro de cálculo, sem nenhuma chamada espúria de ferramenta nem "
        "alucinação nos itens privados/futuros.",
    )
    add_figure(
        doc,
        "Figura 2 — Sub-acionamento de busca em escala 3B e contraste arquitetural de loops vs. over-calling (N = 500)",
        RES_500_DIR / "fig2_patologias_multimodelo_500.png",
        source="Fonte: Elaborado pelos autores a partir dos 4.500 logs oficiais (2026).",
        width_cm=15.0,
    )
    add_para(
        doc,
        "Entretanto, ao monitorar a taxa de uso de ferramentas nos Blocos B1 e B2 (onde a ferramenta é genuinamente "
        "necessária), emergiu uma patologia inversa e inédita para modelos compactos: o sub-acionamento "
        "(under-calling) progressivo no Qwen2.5-3B-Instruct (Figura 2A). Enquanto o Qwen2.5-7B manteve acionamento "
        "constante de busca no HotpotQA (98,7% em Q8_0, 98,0% em Q4_K_M e 98,7% em IQ2_M), o Qwen2.5-3B despencou de "
        "91,3% em Q8_0 para 57,3% em Q4_K_M e apenas 26,0% em IQ2_M (com o uso de Python no GSM8K caindo de 26,0% "
        "para 6,0%), explicando o colapso de sua acurácia no HotpotQA de 36,0% para 18,7%. Esse padrão contrasta "
        "diretamente com a poda estrutural de 50% de neurônios MLP em 27B relatada por Andrade (2026a), que gerava "
        "over-calling compulsivo (98%): a quantização por matriz de importância preserva a inibição de ferramentas "
        "em cenários triviais/irrespondíveis, mas abaixo de 7B parâmetros enfraquece o gatilho de invocação ativa "
        "de ferramentas em tarefas complexas.",
    )
    add_para(
        doc,
        "A Figura 2B destaca ainda uma forte divergência arquitetural na incidência de loops de repetição. Enquanto "
        "a família Qwen2.5 manteve loops residuais (0,2%–0,6% no 7B; 0,8%–3,0% no 3B), o Meta-Llama-3.1-8B-Instruct "
        "apresentou taxas de loop entre 6,6% e 9,6% no agregado global — chegando a 14,0%–19,3% no HotpotQA e "
        "8,0%–14,0% no GSM8K mesmo em Q8_0 —, o que limita sua acurácia absoluta com ferramentas (44,4%–48,4%) frente "
        "ao Qwen2.5-7B (56,0%). Quebras de sintaxe de tags mantiveram-se abaixo de 1,0% em todas as nove execuções "
        "(máximo de 0,8% no Llama-3.1-8B IQ2_M).",
    )

    add_section(doc, "4.4 Fronteira de Pareto Prática para Implantação Local e Limitações", level=2)
    add_para(
        doc,
        "A Figura 3 sintetiza a decisão prática de engenharia unindo os dois ambientes de hardware avaliados. Na "
        "placa de entrada AMD RX 580 2048SP de 8 GB (Figura 3A), o formato Q4_K_M posiciona-se de forma incontestável "
        "como o ponto ótimo operacional: entrega 10,44 ± 0,40 tok/s ponta a ponta (aceleração de 1,88x sobre os "
        "5,55 ± 0,24 tok/s de Q8_0; 5,81x em decodificação pura tg128) e, na amostra expandida de N = 500, atinge "
        "retenção exata R_ferramentas = 1,000 (superando com folga o corte pré-registrado de 0,95 de H3). Já o "
        "painel direito (Figura 3B) comprova que, mesmo quando não há VRAM cliff (Tesla T4 de 16 GB com CUDA), "
        "Q4_K_M permanece simultaneamente o nível mais rápido em geração pura e ponta a ponta nos três modelos, "
        "tornando IQ2_M estritamente dominado na fronteira de Pareto tanto em placas não-CUDA quanto em CUDA — "
        "justificável apenas quando a VRAM física for estritamente inferior a 4,5 GB para um modelo 7B/8B.",
    )
    add_figure(
        doc,
        "Figura 3 — Fronteira de Pareto na RX 580 (Vulkan, 8 GB) e replicação da inversão Q4_K_M > IQ2_M na Tesla T4 (CUDA)",
        RES_500_DIR / "fig3_hardware_rx580_vs_t4.png",
        source="Fonte: Elaborado pelos autores a partir dos logs RX 580 (N = 200) e benchmarks T4 CUDA (b13718, r = 3, 2026).",
        width_cm=15.0,
    )
    add_para(
        doc,
        "Por transparência metodológica, destacam-se quatro limitações remanescentes. Primeiro, embora a expansão "
        "para N = 500 e três modelos tenha superado as limitações amostrais da fase âncora, a bateria completa de "
        "4.500 execuções utilizou aceleração CUDA (validada contra Vulkan por concordância de 94,0%–96,5% e "
        "p >= 0,774), enquanto as medições de consumo sob restrição de 8 GB concentraram-se no Qwen2.5-7B na RX 580. "
        "Segundo, o Bloco C empregou itens triviais e irrespondíveis bem separados semanticamente; prompts com "
        "ambiguidade epistêmica limítrofe podem revelar degradações metacognitivas sutis sob 2 bits. Terceiro, o "
        "avaliador de EM do harness aceita correspondência de substring normalizada após extração da tag <answer>, "
        "critério uniforme entre todas as quantizações mas mais permissivo que correspondência estrita em respostas "
        "verbosas. Por fim, o estudo restringiu-se a modelos densos (3B–8B) e janela fixa de 4.096 tokens, sem "
        "explorar arquiteturas Mixture-of-Experts nem quantização do KV cache.",
    )

    # ===================== 5 CONCLUSÃO =====================
    add_section(doc, "5 CONCLUSÃO", level=1)
    add_para(
        doc,
        "Este trabalho conduziu uma investigação empírica determinística e reproduzível totalizando 5.100 avaliações "
        "reais pareadas (600 âncora em AMD Radeon RX 580 Vulkan + 4.500 na matriz completa de 500 itens × 3 modelos "
        "× 3 quantizações em NVIDIA Tesla T4 CUDA, além de benchmarks em CPU Intel i5-7400), respondendo de forma "
        "acionável aos dilemas de implantação local de LLMs sob restrição de hardware e conformidade com a LGPD.",
    )
    add_para(
        doc,
        "Conclui-se, primeiro, que a quantização de 4 bits (Q4_K_M) estabelece o ponto ótimo universal da fronteira "
        "de Pareto: preserva integralmente o desempenho cognitivo de Q8_0 nos três modelos avaliados (todos p > 0,11; "
        "R = 1,000 em ferramentas no Qwen2.5-7B e R = 1,090 no Meta-Llama-3.1-8B), elimina o colapso de VRAM em "
        "placas acessíveis de 8 GB (5,81x mais rápido em tg128 na RX 580; 4,87x sobre a CPU AVX2) e supera IQ2_M em "
        "velocidade de geração inclusive em GPUs NVIDIA CUDA. Segundo, confirma-se estritamente a dissociação entre "
        "memória paramétrica e raciocínio com ferramentas sob 2 bits no Meta-Llama-3.1-8B-Instruct (+43,9 pp; "
        "R_fatos = 0,543 vs. R_ferramentas = 0,982), demonstrando que ferramentas locais resgatam o desempenho de "
        "modelos de alta carga factual comprimidos, enquanto arquiteturas menores ou mais voltadas a cálculo "
        "(Qwen2.5-3B/7B) sofrem erosão mais simétrica. Terceiro, a ausência universal de over-calling (0,0%) "
        "combinada à descoberta de sub-acionamento de busca no 3B (91,3% -> 26,0%) e à alta taxa de loops no "
        "Llama-3.1-8B (6,6%–9,6%) evidencia que a escolha de modelo e quantização para sistemas agênticos locais "
        "deve auditar conjuntamente acurácia, disciplina de ferramentas e estabilidade de geração. Como trabalhos "
        "futuros, propõe-se estender o harness a modelos Mixture-of-Experts compactos, testes de ambiguidade "
        "epistêmica fina e quantização conjunta de pesos e KV cache em contextos longos (> 16K tokens).",
    )

    # ===================== REFERÊNCIAS ABNT =====================
    add_references(
        doc,
        [
            "ALLEN-ZHU, Z.; LI, Y. Physics of language models: part 3.3, knowledge capacity scaling laws. arXiv preprint, arXiv:2404.05405, 2024.",
            "ANDRADE, A. D. S. Model Condensation: extracting the abstract core of rational intelligence from large language models (v2.4). Hugging Face Datasets, 2026a. Disponível em: https://huggingface.co/datasets/FardoX/model-condensation-thesis. Acesso em: 26 dez. 2026.",
            "ANDRADE, A. D. S. PRISM: Fast, Memory-Efficient CPU Inference for Frozen Language Models via Sparse Attention and 4-Bit KV Compression. Hugging Face, 2026b. Disponível em: https://huggingface.co/FardoX/PRISM. Acesso em: 26 dez. 2026.",
            "BRASIL. Lei nº 13.709, de 14 de agosto de 2018. Lei Geral de Proteção de Dados Pessoais (LGPD). Diário Oficial da União, Brasília, DF, 15 ago. 2018.",
            "COBBE, K. et al. Training verifiers to solve math word problems. arXiv preprint, arXiv:2110.14168, 2021.",
            "DETTMERS, T. et al. QLoRA: efficient finetuning of quantized LLMs. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 36., 2023. Proceedings [...]. Curran Associates, 2023.",
            "FRANTAR, E. et al. GPTQ: accurate post-training quantization for generative pre-trained transformers. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2023. Proceedings [...]. OpenReview, 2023.",
            "GERGANOV, G. et al. llama.cpp: LLM inference in C/C++ (release b13718, Vulkan and CUDA backends). GitHub, 2026. Disponível em: https://github.com/ggml-org/llama.cpp. Acesso em: 29 dez. 2026.",
            "GRATTAFIORI, A. et al. The Llama 3 Herd of Models. arXiv preprint, arXiv:2407.21783, 2024.",
            "JIN, M. et al. Disentangling memory and reasoning ability in large language models. In: ANNUAL MEETING OF THE ASSOCIATION FOR COMPUTATIONAL LINGUISTICS (ACL), 63., 2025. Proceedings [...]. ACL, 2025.",
            "JOSHI, M. et al. TriviaQA: a large scale distantly supervised challenge dataset for reading comprehension. In: ANNUAL MEETING OF THE ASSOCIATION FOR COMPUTATIONAL LINGUISTICS (ACL), 55., 2017. Proceedings [...]. ACL, 2017. p. 1601–1611.",
            "LEWIS, P. et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 33., 2020. Proceedings [...]. Curran Associates, 2020. p. 9459–9474.",
            "LIN, J. et al. AWQ: activation-aware weight quantization for LLM compression and acceleration. In: PROCEEDINGS OF MACHINE LEARNING AND SYSTEMS (MLSys), 6., 2024. Proceedings [...]. MLSys, 2024.",
            "LING, Z. et al. Abstention inflation: probing epistemic uncertainty and refusal behavior in large language models. arXiv preprint, arXiv:2507.16199, 2025.",
            "MA, S. et al. The era of 1-bit LLMs: all large language models are in 1.58 bits. arXiv preprint, arXiv:2402.17764, 2024.",
            "MCNEMAR, Q. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, v. 12, n. 2, p. 153–157, jun. 1947.",
            "QWEN TEAM. Qwen2.5 Technical Report. arXiv preprint, arXiv:2412.15115, 2024.",
            "VASWANI, A. et al. Attention is all you need. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 30., 2017. Proceedings [...]. Curran Associates, 2017. p. 5998–6008.",
            "YANG, Z. et al. HotpotQA: a dataset for diverse, explainable multi-hop question answering. In: CONFERENCE ON EMPIRICAL METHODS IN NATURAL LANGUAGE PROCESSING (EMNLP), 2018. Proceedings [...]. ACL, 2018. p. 2369–2380.",
            "YAO, S. et al. ReAct: synergizing reasoning and acting in language models. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2023. Proceedings [...]. OpenReview, 2023.",
        ],
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "Submissao_DuploCego" if blind else "Final_ComAutores"
    out_path = OUT_DIR / f"Artigo1_Revista_DataPoint_{suffix}.docx"
    doc.save(str(out_path))
    print(f"[OK] {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    generate_artigo1(blind=True)
    generate_artigo1(blind=False)
