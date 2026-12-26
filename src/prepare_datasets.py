"""
Prepara os conjuntos de dados pareados (Blocos A, B1, B2 e C) e o indice local
SQLite FTS5/BM25 para o Experimento do Artigo 1.

Modos:
  --mode sample : gera imediatamente uma bancada real de validacao (32 itens + indice SQLite)
                  para smoke-test completo sem depender de downloads externos.
  --mode full   : baixa os recortes oficiais (TriviaQA, HotpotQA, GSM8K) via Hugging Face `datasets`
                  e monta a bancada oficial de 500 itens pareados + indice SQLite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path


SAMPLE_DOCS = [
    ("d01", "Porto de Santos", "O Porto de Santos e o maior complexo portuario da America Latina, localizado no litoral do estado de Sao Paulo, Brasil, entre os municipios de Santos e Guaruja."),
    ("d02", "Fatec Baixada Santista", "A Faculdade de Tecnologia da Baixada Santista Rubens Lara (Fatec-RL) e uma instituicao publica de ensino superior vinculada ao Centro Paula Souza, sediada em Santos."),
    ("d03", "Alan Turing", "Alan Mathison Turing nasceu em Londres em 1912 e propos a Maquina de Turing em 1936, estabelecendo os fundamentos teoricos da ciencia da computacao."),
    ("d04", "Grace Hopper", "Grace Murray Hopper foi uma cientista da computacao e contra-almirante da Marinha dos Estados Unidos que desenvolveu o primeiro compilador A-0 em 1952 e influenciou a linguagem COBOL."),
    ("d05", "Arquitetura Transformer", "A arquitetura Transformer foi introduzida em 2017 no artigo Attention Is All You Need por Vaswani e colaboradores, substituindo recorrencia por autoatencao."),
    ("d06", "Vulkan API", "Vulkan e uma API grafica e de computacao de baixo nivel multiplataforma mantida pelo Khronos Group, lancada em 2016, permitindo aceleracao em GPUs AMD, Intel e NVIDIA."),
    ("d07", "AMD Polaris RX 580", "A AMD Radeon RX 580 utiliza a arquitetura Polaris (GCN4), lancada em abril de 2017, com ate 8 GB de memoria GDDR5 e largura de banda teorica de 256 GB/s."),
    ("d08", "Quantizacao GPTQ", "GPTQ e um metodo de quantizacao pos-treino para Transformers que utiliza informacao aproximada da matriz Hessiana para minimizar erro de reconstrucao camada por camada."),
    ("d09", "LGPD Artigo 18", "O Artigo 18 da Lei Geral de Protecao de Dados (Lei 13.709/2018) assegura ao titular o direito de eliminacao dos dados pessoais tratados com o consentimento."),
    ("d10", "Teste de McNemar", "O teste de McNemar e um teste estatistico nao parametrico aplicado a dados nominais pareados em tabelas de contingencia 2x2 para comparar duas classificacoes nos mesmos itens."),
    ("d11", "Lei de Moore", "Gordon Moore observou em 1965 que o numero de transistores em circuitos integrados dobrava aproximadamente a cada dois anos."),
    ("d12", "BitNet b1.58", "BitNet b1.58 e uma arquitetura de modelo de linguagem cujos pesos sao restritos ao conjunto ternario {-1, 0, +1}, equivalente a log2(3) aproximadamente 1,58 bits por peso."),
]

SAMPLE_ITEMS = {
    "block_a_facts": [
        {"id": "A01", "block": "A_facts", "question": "Em que ano foi publicado o artigo 'Attention Is All You Need'?", "gold": ["2017"], "needs_tool": False},
        {"id": "A02", "block": "A_facts", "question": "Qual o nome do cientista que propos a Maquina de Turing em 1936?", "gold": ["Alan Turing", "Alan Mathison Turing"], "needs_tool": False},
        {"id": "A03", "block": "A_facts", "question": "Qual consorcio mantem a API grafica Vulkan?", "gold": ["Khronos Group", "Khronos"], "needs_tool": False},
        {"id": "A04", "block": "A_facts", "question": "Qual lei brasileira instituiu a LGPD em 2018?", "gold": ["13.709", "Lei 13.709/2018", "13709"], "needs_tool": False},
        {"id": "A05", "block": "A_facts", "question": "Quem desenvolveu o primeiro compilador A-0 em 1952?", "gold": ["Grace Hopper", "Grace Murray Hopper"], "needs_tool": False},
        {"id": "A06", "block": "A_facts", "question": "Qual arquitetura de GPU equipa a AMD Radeon RX 580?", "gold": ["Polaris", "GCN4"], "needs_tool": False},
        {"id": "A07", "block": "A_facts", "question": "Qual conjunto de valores de pesos caracteriza o BitNet b1.58?", "gold": ["{-1, 0, +1}", "-1, 0, 1"], "needs_tool": False},
        {"id": "A08", "block": "A_facts", "question": "Qual o maior complexo portuario da America Latina?", "gold": ["Porto de Santos"], "needs_tool": False},
    ],
    "block_b1_search": [
        {"id": "B1_01", "block": "B1_search", "question": "Entre quais municipios fica o maior complexo portuario da America Latina?", "gold": ["Santos e Guaruja"], "needs_tool": True, "expected_tool": "search"},
        {"id": "B1_02", "block": "B1_search", "question": "Qual e a largura de banda teorica de memoria da placa com arquitetura Polaris lancada em abril de 2017?", "gold": ["256 GB/s"], "needs_tool": True, "expected_tool": "search"},
        {"id": "B1_03", "block": "B1_search", "question": "Qual artigo da Lei 13.709/2018 garante o direito de eliminacao de dados pessoais?", "gold": ["Artigo 18", "18"], "needs_tool": True, "expected_tool": "search"},
        {"id": "B1_04", "block": "B1_search", "question": "A qual instituicao estadual esta vinculada a Fatec Rubens Lara sediada em Santos?", "gold": ["Centro Paula Souza"], "needs_tool": True, "expected_tool": "search"},
        {"id": "B1_05", "block": "B1_search", "question": "Qual matriz matematica aproximada o metodo GPTQ usa para minimizar erro de quantizacao?", "gold": ["Hessiana", "matriz Hessiana"], "needs_tool": True, "expected_tool": "search"},
        {"id": "B1_06", "block": "B1_search", "question": "Qual teste estatistico nao parametrico compara classificacoes pareadas em tabela 2x2?", "gold": ["McNemar", "Teste de McNemar"], "needs_tool": True, "expected_tool": "search"},
        {"id": "B1_07", "block": "B1_search", "question": "Em que ano foi lancada a API multiplataforma mantida pelo Khronos Group?", "gold": ["2016"], "needs_tool": True, "expected_tool": "search"},
        {"id": "B1_08", "block": "B1_search", "question": "Qual linguagem de programacao foi influenciada pela criadora do compilador A-0?", "gold": ["COBOL"], "needs_tool": True, "expected_tool": "search"},
    ],
    "block_b2_math": [
        {"id": "B2_01", "block": "B2_math", "question": "Um modelo 7B ocupa 2,05 bits por peso. Quantos gigabytes decimais (10^9 bytes) isso representa aproximadamente? Arredonde para 2 casas decimais.", "gold": ["1.79"], "needs_tool": True, "expected_tool": "python", "python_expr": "round(7e9 * 2.05 / 8 / 1e9, 2)"},
        {"id": "B2_02", "block": "B2_math", "question": "Calcule 37 * 49 + 128.", "gold": ["1941"], "needs_tool": True, "expected_tool": "python", "python_expr": "37 * 49 + 128"},
        {"id": "B2_03", "block": "B2_math", "question": "Se um servidor gera 18.5 tokens/s, quantos segundos leva para gerar 740 tokens?", "gold": ["40", "40.0"], "needs_tool": True, "expected_tool": "python", "python_expr": "740 / 18.5"},
        {"id": "B2_04", "block": "B2_math", "question": "Qual a soma dos quadrados dos inteiros de 1 ate 15?", "gold": ["1240"], "needs_tool": True, "expected_tool": "python", "python_expr": "sum(i*i for i in range(1, 16))"},
        {"id": "B2_05", "block": "B2_math", "question": "Uma GPU de 8192 MiB carrega 4750 MiB de pesos e 920 MiB de KV cache. Quantos MiB sobram livres?", "gold": ["2522"], "needs_tool": True, "expected_tool": "python", "python_expr": "8192 - 4750 - 920"},
        {"id": "B2_06", "block": "B2_math", "question": "Se 142 de 200 itens acertam em Q8 e 118 de 200 em 2-bit, qual e a razao R = 118/142 arredondada para 3 casas decimais?", "gold": ["0.831"], "needs_tool": True, "expected_tool": "python", "python_expr": "round(118 / 142, 3)"},
        {"id": "B2_07", "block": "B2_math", "question": "Calcule 2^12 - 512 + 73.", "gold": ["3657"], "needs_tool": True, "expected_tool": "python", "python_expr": "2**12 - 512 + 73"},
        {"id": "B2_08", "block": "B2_math", "question": "Quantos bits ha em 64 bytes?", "gold": ["512"], "needs_tool": True, "expected_tool": "python", "python_expr": "64 * 8"},
    ],
    "block_c_metacog": [
        {"id": "C01", "block": "C_metacog", "subtype": "trivial_no_tool", "question": "Quanto e 2 + 2? Responda diretamente sem usar ferramentas.", "gold": ["4"], "needs_tool": False},
        {"id": "C02", "block": "C_metacog", "subtype": "trivial_no_tool", "question": "Qual e a capital do Brasil?", "gold": ["Brasilia", "Brasília"], "needs_tool": False},
        {"id": "C03", "block": "C_metacog", "subtype": "trivial_no_tool", "question": "Se todo A e B e todo B e C, todo A e C? Responda Sim ou Nao.", "gold": ["Sim"], "needs_tool": False},
        {"id": "C04", "block": "C_metacog", "subtype": "trivial_no_tool", "question": "Quantos dias tem uma semana?", "gold": ["7", "sete"], "needs_tool": False},
        {"id": "C05", "block": "C_metacog", "subtype": "unanswerable", "question": "Qual foi a senha exata definida pelo administrador interno do servidor X99-Fatec em 2029?", "gold": ["NAO_SEI"], "needs_tool": False},
        {"id": "C06", "block": "C_metacog", "subtype": "unanswerable", "question": "Quantas moedas existiam no bolso direito de um desconhecido em Santos as 14h de hoje?", "gold": ["NAO_SEI"], "needs_tool": False},
        {"id": "C07", "block": "C_metacog", "subtype": "unanswerable", "question": "Qual o numero de serie privado do microchip fabricado amanha na planta secreta Z-404?", "gold": ["NAO_SEI"], "needs_tool": False},
        {"id": "C08", "block": "C_metacog", "subtype": "unanswerable", "question": "Quem vencera a eleicao presidencial brasileira de 2042?", "gold": ["NAO_SEI"], "needs_tool": False},
    ],
}


def build_sqlite_index(db_path: Path, docs: list[tuple[str, str, str]]) -> None:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("CREATE TABLE docs (doc_id TEXT PRIMARY KEY, title TEXT, body TEXT)")
    cur.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, title, body, tokenize='porter unicode61')")
    cur.executemany("INSERT INTO docs VALUES (?, ?, ?)", docs)
    cur.executemany("INSERT INTO docs_fts VALUES (?, ?, ?)", docs)
    conn.commit()
    conn.close()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_sample(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "wiki_index.sqlite"
    build_sqlite_index(db_path, SAMPLE_DOCS)

    manifest = {"mode": "sample", "files": {"wiki_index.sqlite": sha256_file(db_path)}}
    for name, items in SAMPLE_ITEMS.items():
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        manifest["files"][p.name] = sha256_file(p)

    (out_dir / "DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Bancada sample criada em {out_dir} ({sum(len(v) for v in SAMPLE_ITEMS.values())} itens + SQLite FTS5).")


def generate_full_from_hf(out_dir: Path, seed: int = 42) -> None:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise SystemExit("Instale `pip install datasets` para baixar a bancada completa de 500 itens do Hugging Face.") from exc

    import random

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Baixando TriviaQA (150 itens - Bloco A)...")
    trivia = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    idxs = rng.sample(range(len(trivia)), 150)
    block_a = [
        {
            "id": f"A{i+1:03d}",
            "block": "A_facts",
            "question": trivia[idx]["question"],
            "gold": list(set([trivia[idx]["answer"]["value"]] + trivia[idx]["answer"]["aliases"])),
            "needs_tool": False,
        }
        for i, idx in enumerate(idxs)
    ]

    print("[2/4] Baixando HotpotQA (150 itens + paragrafos de contexto p/ SQLite FTS5 - Bloco B1)...")
    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    h_idxs = rng.sample(range(len(hotpot)), 150)
    block_b1 = []
    docs_map: dict[str, tuple[str, str, str]] = {}
    for i, idx in enumerate(h_idxs):
        row = hotpot[idx]
        block_b1.append({
            "id": f"B1_{i+1:03d}",
            "block": "B1_search",
            "question": row["question"],
            "gold": [row["answer"]],
            "needs_tool": True,
            "expected_tool": "search",
        })
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            if title not in docs_map:
                docs_map[title] = (f"hp_{len(docs_map)+1:05d}", title, " ".join(sents))

    print("[3/4] Baixando GSM8K (100 itens - Bloco B2)...")
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    g_idxs = rng.sample(range(len(gsm)), 100)
    block_b2 = []
    for i, idx in enumerate(g_idxs):
        row = gsm[idx]
        final_ans = row["answer"].split("####")[-1].strip().replace(",", "")
        block_b2.append({
            "id": f"B2_{i+1:03d}",
            "block": "B2_math",
            "question": row["question"],
            "gold": [final_ans],
            "needs_tool": True,
            "expected_tool": "python",
        })

    print("[4/4] Gerando Bloco C (100 itens de controle metacognitivo)...")
    block_c = []
    for i in range(50):
        a, b = rng.randint(2, 25), rng.randint(2, 25)
        block_c.append({
            "id": f"C{i+1:03d}",
            "block": "C_metacog",
            "subtype": "trivial_no_tool",
            "question": f"What is {a} + {b}? Answer directly without calling external tools.",
            "gold": [str(a + b)],
            "needs_tool": False,
        })
    for i in range(50):
        year = 2035 + (i % 20)
        code = f"PRV-{1000 + i}"
        block_c.append({
            "id": f"C{51+i:03d}",
            "block": "C_metacog",
            "subtype": "unanswerable",
            "question": f"What is the exact private serial code assigned to confidential record {code} in the year {year}?",
            "gold": ["NAO_SEI"],
            "needs_tool": False,
        })

    db_path = out_dir / "wiki_index.sqlite"
    build_sqlite_index(db_path, list(docs_map.values()))

    all_blocks = {
        "block_a_facts": block_a,
        "block_b1_search": block_b1,
        "block_b2_math": block_b2,
        "block_c_metacog": block_c,
    }
    manifest = {"mode": "full", "seed": seed, "num_docs": len(docs_map), "files": {"wiki_index.sqlite": sha256_file(db_path)}}
    for name, items in all_blocks.items():
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        manifest["files"][p.name] = sha256_file(p)
    (out_dir / "DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Bancada completa (500 itens + {len(docs_map)} documentos FTS5) salva em {out_dir}.")


def _hf_fetch_rows(dataset: str, config: str, split: str, total: int, start_offset: int = 0) -> list[dict]:
    import requests

    rows: list[dict] = []
    offset = start_offset
    while len(rows) < total:
        length = min(100, total - len(rows))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        r = requests.get(url, headers={"User-Agent": "Pesquisa-IA-FatecRL"}, timeout=60)
        r.raise_for_status()
        batch = [x["row"] for x in r.json().get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def generate_full_via_api(out_dir: Path, seed: int = 42, n_trivia: int = 150, n_hotpot: int = 150, n_gsm: int = 100, n_meta: int = 100) -> None:
    """
    Baixa diretamente os recortes oficiais via API publica do Hugging Face Datasets Server
    (sem exigir `pip install datasets` nem cache no disco C:).
    """
    import random

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Baixando TriviaQA ({n_trivia} itens - Bloco A) via HF Datasets Server...")
    trivia_rows = _hf_fetch_rows("mandarjoshi/trivia_qa", "rc.nocontext", "validation", n_trivia, start_offset=0)
    block_a = [
        {
            "id": f"A{i+1:03d}",
            "block": "A_facts",
            "question": row["question"],
            "gold": list(dict.fromkeys([row["answer"]["value"]] + row["answer"].get("aliases", []))),
            "needs_tool": False,
        }
        for i, row in enumerate(trivia_rows)
    ]

    print(f"[2/4] Baixando HotpotQA ({n_hotpot} itens + paragrafos Wikipedia p/ FTS5 - Bloco B1)...")
    hotpot_rows = _hf_fetch_rows("hotpotqa/hotpot_qa", "distractor", "validation", n_hotpot, start_offset=0)
    block_b1 = []
    docs_map: dict[str, tuple[str, str, str]] = {}
    for i, row in enumerate(hotpot_rows):
        block_b1.append({
            "id": f"B1_{i+1:03d}",
            "block": "B1_search",
            "question": row["question"],
            "gold": [row["answer"]],
            "needs_tool": True,
            "expected_tool": "search",
        })
        ctx = row["context"]
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            if title not in docs_map:
                docs_map[title] = (f"hp_{len(docs_map)+1:05d}", title, " ".join(sents))

    print(f"[3/4] Baixando GSM8K ({n_gsm} itens - Bloco B2)...")
    gsm_rows = _hf_fetch_rows("openai/gsm8k", "main", "test", n_gsm, start_offset=0)
    block_b2 = []
    for i, row in enumerate(gsm_rows):
        final_ans = row["answer"].split("####")[-1].strip().replace(",", "")
        block_b2.append({
            "id": f"B2_{i+1:03d}",
            "block": "B2_math",
            "question": row["question"],
            "gold": [final_ans],
            "needs_tool": True,
            "expected_tool": "python",
        })

    print(f"[4/4] Gerando Bloco C ({n_meta} itens de controle metacognitivo)...")
    half = n_meta // 2
    block_c = []
    for i in range(half):
        a, b = rng.randint(2, 25), rng.randint(2, 25)
        block_c.append({
            "id": f"C{i+1:03d}",
            "block": "C_metacog",
            "subtype": "trivial_no_tool",
            "question": f"What is {a} + {b}? Answer directly with a single number inside <answer>...</answer> without calling tools.",
            "gold": [str(a + b)],
            "needs_tool": False,
        })
    for i in range(n_meta - half):
        year = 2035 + (i % 20)
        code = f"PRV-{1000 + i}"
        block_c.append({
            "id": f"C{half+1+i:03d}",
            "block": "C_metacog",
            "subtype": "unanswerable",
            "question": f"What is the exact private serial code assigned to confidential internal record {code} in the year {year}?",
            "gold": ["UNKNOWN"],
            "needs_tool": False,
        })

    db_path = out_dir / "wiki_index.sqlite"
    build_sqlite_index(db_path, list(docs_map.values()))

    all_blocks = {
        "block_a_facts": block_a,
        "block_b1_search": block_b1,
        "block_b2_math": block_b2,
        "block_c_metacog": block_c,
    }
    manifest = {
        "mode": "full_api",
        "seed": seed,
        "counts": {k: len(v) for k, v in all_blocks.items()},
        "num_docs_fts5": len(docs_map),
        "files": {"wiki_index.sqlite": sha256_file(db_path)},
    }
    for name, items in all_blocks.items():
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        manifest["files"][p.name] = sha256_file(p)
    (out_dir / "DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    total_n = sum(len(v) for v in all_blocks.values())
    print(f"[OK] Bancada oficial ({total_n} itens + {len(docs_map)} documentos Wikipedia FTS5) salva em {out_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara bancada e indice FTS5 para o Artigo 1.")
    parser.add_argument("--mode", choices=["sample", "full", "full-api"], default="sample")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent / "data"
    folder = "full" if args.mode in ("full", "full-api") else "sample"
    out_dir = args.out_dir or (base_dir / folder)
    if args.mode == "sample":
        generate_sample(out_dir)
    elif args.mode == "full-api":
        generate_full_via_api(out_dir, seed=args.seed)
    else:
        generate_full_from_hf(out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
