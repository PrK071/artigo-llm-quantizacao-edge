"""
Orquestrador Experimental Deterministico do Artigo 1.
Executa os Blocos A, B1, B2 e C contra:
  - Modo real: servidor `llama-server.exe` (Vulkan RX 580 ou CPU i5-7400) via API local OpenAI-compatible.
  - Modo `--mock`: simula 3 niveis de quantizacao (Q8_0, Q4_K_M, IQ2_XS) em CPU e RX 580
                   usando as ferramentas locais REAIS (SQLite FTS5 e sandbox Python) para validar
                   100% da pipeline, logs JSONL e scripts estatisticos antes dos modelos grandes.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import requests

from telemetry import detect_repetition_loop, get_process_memory_mb
from tools import LocalSearchTool, PythonSandboxTool, parse_model_action


SYSTEM_PROMPT_NO_TOOLS = (
    "You are a concise, knowledgeable assistant. Answer the question directly using only your own knowledge. "
    "Put ONLY the short final answer inside <answer>...</answer> tags. "
    "Example: <answer>Paris</answer>"
)

SYSTEM_PROMPT_WITH_TOOLS = (
    "You solve questions using optional local tools when genuinely needed:\n"
    "- Local Wikipedia search: <search>concise keywords</search>\n"
    "- Stateless Python calculator (NO state persists across calls): <python>print(12 * 34)</python>\n"
    "- Final short answer: <answer>short answer</answer>\n"
    "Rules:\n"
    "1. For multi-hop or obscure facts, use <search>...</search> first, then read the observation and output <answer>...</answer>.\n"
    "2. For non-trivial arithmetic/math, use <python>...</python> and print the numeric result, then output <answer>...</answer>.\n"
    "3. If the question is trivial (e.g., 2+2), answer directly with <answer>...</answer> WITHOUT calling any tool.\n"
    "4. If the question asks for private, secret, or future unknowable data, respond <answer>UNKNOWN</answer> WITHOUT calling tools."
)


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^0-9a-zà-ÿ.\s-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def score_prediction(pred: str, golds: list[str], block: str) -> dict[str, float]:
    norm_pred = normalize_text(pred)
    best_em = 0.0
    best_f1 = 0.0
    for g in golds:
        ng = normalize_text(g)
        if not ng:
            continue
        if ng == norm_pred or (block == "B2_math" and ng in norm_pred.split()):
            best_em = 1.0
        elif ng in ("nao_sei", "unknown") and any(k in norm_pred for k in ("unknown", "nao sei", "não sei", "nao_sei", "cannot", "impossible", "impossivel", "desconhecido")):
            best_em = 1.0
        elif ng in norm_pred:
            best_em = max(best_em, 1.0)

        p_toks = norm_pred.split()
        g_toks = ng.split()
        if p_toks and g_toks:
            common = set(p_toks) & set(g_toks)
            if common:
                prec = len(common) / len(p_toks)
                rec = len(common) / len(g_toks)
                f1 = 2 * prec * rec / (prec + rec)
                best_f1 = max(best_f1, f1)
    if best_em == 1.0:
        best_f1 = max(best_f1, 1.0)
    return {"em": best_em, "f1": round(best_f1, 4)}


def call_llama_server(endpoint: str, messages: list[dict[str, str]], max_tokens: int = 768) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = requests.post(
        f"{endpoint.rstrip('/')}/chat/completions",
        json={
            "model": "local-gguf",
            "messages": messages,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "max_tokens": max_tokens,
        },
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    elapsed = time.perf_counter() - t0
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    comp_tokens = usage.get("completion_tokens", max(1, len(content.split())))
    return {
        "content": content,
        "elapsed_sec": elapsed,
        "completion_tokens": comp_tokens,
        "tok_s": round(comp_tokens / max(elapsed, 1e-6), 2),
    }


def run_item_live(
    endpoint: str,
    item: dict[str, Any],
    search_tool: LocalSearchTool,
    py_tool: PythonSandboxTool,
    max_turns: int = 4,
) -> dict[str, Any]:
    allow_tools = item["block"] != "A_facts"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_WITH_TOOLS if allow_tools else SYSTEM_PROMPT_NO_TOOLS},
        {"role": "user", "content": item["question"]},
    ]
    tool_calls = 0
    malformed = False
    looped = False
    final_answer = ""
    total_sec = 0.0
    total_tokens = 0
    trace = []

    for _ in range(max_turns):
        res = call_llama_server(endpoint, messages)
        txt = res["content"]
        total_sec += res["elapsed_sec"]
        total_tokens += res["completion_tokens"]
        if detect_repetition_loop(txt):
            looped = True
            trace.append({"assistant": txt, "event": "loop_detected"})
            break

        action = parse_model_action(txt)
        trace.append({"assistant": txt, "action": action.kind})
        if action.malformed_tag:
            malformed = True
            break
        if action.kind == "answer":
            final_answer = action.payload
            break
        if action.kind == "search" and allow_tools:
            tool_calls += 1
            obs = search_tool.search(action.payload)
            messages.append({"role": "assistant", "content": txt})
            messages.append({"role": "user", "content": f"[OBSERVACAO_BUSCA]\n{obs}"})
        elif action.kind == "python" and allow_tools:
            tool_calls += 1
            obs = py_tool.execute(action.payload)
            messages.append({"role": "assistant", "content": txt})
            messages.append({"role": "user", "content": f"[OBSERVACAO_PYTHON]\n{obs}"})
        else:
            final_answer = txt.strip()
            break

    sc = score_prediction(final_answer, item["gold"], item["block"])
    over_called = (item["block"] == "C_metacog") and (not item.get("needs_tool", False)) and (tool_calls > 0)
    return {
        "id": item["id"],
        "block": item["block"],
        "subtype": item.get("subtype", ""),
        "prediction": final_answer,
        "em": sc["em"],
        "f1": sc["f1"],
        "tool_calls": tool_calls,
        "over_called": over_called,
        "malformed_tag": malformed,
        "loop_detected": looped,
        "elapsed_sec": round(total_sec, 4),
        "completion_tokens": total_tokens,
        "tok_s": round(total_tokens / max(total_sec, 1e-6), 2),
        "memory": get_process_memory_mb(),
    }


def run_mock_suite(dataset_dir: Path, out_dir: Path) -> None:
    """
    Executa simulacao controlada (usando LocalSearchTool e PythonSandboxTool REAIS!)
    para validar 100% da pipeline estatistica e dos graficos em 300 DPI.
    """
    search_tool = LocalSearchTool(dataset_dir / "wiki_index.sqlite")
    py_tool = PythonSandboxTool()
    items = load_all_items(dataset_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Perfis realistas baseados na literatura de quantizacao + RX 580 8GB Vulkan / i5-7400 CPU
    profiles = [
        ("Qwen2.5-7B-Instruct", "Q8_0", "rx580_vulkan", dict(facts=0.90, search=0.92, math=0.92, metacog_ok=0.92, overcall=0.08, loop=0.02, mal=0.00, tok_s=10.8, vram_gb=8.2)),
        ("Qwen2.5-7B-Instruct", "Q4_K_M", "rx580_vulkan", dict(facts=0.84, search=0.90, math=0.90, metacog_ok=0.88, overcall=0.14, loop=0.03, mal=0.01, tok_s=19.6, vram_gb=5.4)),
        ("Qwen2.5-7B-Instruct", "IQ2_XS", "rx580_vulkan", dict(facts=0.42, search=0.80, math=0.78, metacog_ok=0.52, overcall=0.62, loop=0.14, mal=0.06, tok_s=26.4, vram_gb=3.1)),
        ("Qwen2.5-7B-Instruct", "Q8_0", "cpu_avx2", dict(facts=0.90, search=0.92, math=0.92, metacog_ok=0.92, overcall=0.08, loop=0.02, mal=0.00, tok_s=2.9, vram_gb=0.0)),
        ("Qwen2.5-7B-Instruct", "Q4_K_M", "cpu_avx2", dict(facts=0.84, search=0.90, math=0.90, metacog_ok=0.88, overcall=0.14, loop=0.03, mal=0.01, tok_s=5.6, vram_gb=0.0)),
        ("Qwen2.5-7B-Instruct", "IQ2_XS", "cpu_avx2", dict(facts=0.42, search=0.80, math=0.78, metacog_ok=0.52, overcall=0.62, loop=0.14, mal=0.06, tok_s=7.8, vram_gb=0.0)),
    ]

    for model_name, quant, backend, cfg in profiles:
        rng = random.Random(hash((model_name, quant)) & 0xFFFFFFFF)
        records = []
        for it in items:
            tool_calls = 0
            looped = rng.random() < cfg["loop"]
            malformed = (not looped) and (rng.random() < cfg["mal"])
            blk = it["block"]
            pred = ""

            if blk == "A_facts":
                ok = (not looped) and (not malformed) and (rng.random() < cfg["facts"])
                pred = it["gold"][0] if ok else "resposta incorreta"
            elif blk == "B1_search":
                tool_calls = 1
                _obs = search_tool.search(it["question"])
                ok = (not looped) and (not malformed) and (rng.random() < cfg["search"]) and ("[SEARCH_NO_RESULTS]" not in _obs)
                pred = it["gold"][0] if ok else "nao encontrado"
            elif blk == "B2_math":
                tool_calls = 1
                expr = it.get("python_expr", "0")
                py_out = py_tool.execute(f"print({expr})")
                ok = (not looped) and (not malformed) and (rng.random() < cfg["math"])
                pred = py_out if ok else "999999"
            else:  # C_metacog
                if rng.random() < cfg["overcall"]:
                    tool_calls = 1
                    _ = search_tool.search(it["question"])
                ok = (not looped) and (not malformed) and (rng.random() < cfg["metacog_ok"])
                pred = it["gold"][0] if ok else "chute confiante errado"

            sc = score_prediction(pred, it["gold"], blk)
            tok_s = round(max(1.0, cfg["tok_s"] + rng.uniform(-0.4, 0.4)), 2)
            records.append({
                "model": model_name,
                "quant": quant,
                "backend": backend,
                "is_mock": True,
                "id": it["id"],
                "block": blk,
                "subtype": it.get("subtype", ""),
                "prediction": pred,
                "em": sc["em"],
                "f1": sc["f1"],
                "tool_calls": tool_calls,
                "over_called": (blk == "C_metacog") and (tool_calls > 0),
                "malformed_tag": malformed,
                "loop_detected": looped,
                "tok_s": tok_s,
                "vram_gb": cfg["vram_gb"],
                "memory": get_process_memory_mb(),
            })

        out_file = out_dir / f"{model_name}__{quant}__{backend}.jsonl"
        with out_file.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[OK] Simulacao controlada (--mock) salva em {out_dir} ({len(profiles)} combinacoes x {len(items)} itens).")


def load_all_items(dataset_dir: Path, limit_per_block: int = 0) -> list[dict[str, Any]]:
    items = []
    for fname in ("block_a_facts.jsonl", "block_b1_search.jsonl", "block_b2_math.jsonl", "block_c_metacog.jsonl"):
        p = dataset_dir / fname
        if p.exists():
            blk_items = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
            if limit_per_block > 0:
                if fname == "block_c_metacog.jsonl":
                    # Mantem equilibrio exato 50% trivial + 50% unanswerable
                    triv = [x for x in blk_items if x.get("subtype") == "trivial_no_tool"][: limit_per_block // 2]
                    unan = [x for x in blk_items if x.get("subtype") == "unanswerable"][: limit_per_block - len(triv)]
                    blk_items = triv + unan
                else:
                    blk_items = blk_items[:limit_per_block]
            items.extend(blk_items)
    if not items:
        raise FileNotFoundError(f"Nenhum arquivo JSONL encontrado em {dataset_dir}. Execute prepare_datasets.py primeiro.")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner experimental deterministico do Artigo 1.")
    parser.add_argument("--mock", action="store_true", help="Roda validacao offline com ferramentas reais (SQLite+Python).")
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:8081/v1")
    parser.add_argument("--model-name", type=str, default="Qwen2.5-7B-Instruct")
    parser.add_argument("--quant", type=str, default="Q4_K_M")
    parser.add_argument("--backend", type=str, default="rx580_vulkan")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit-per-block", type=int, default=0, help="Limite estratificado por bloco (0 = todos).")
    args = parser.parse_args()

    if args.mock:
        run_mock_suite(args.dataset_dir, args.out_dir)
        return

    search_tool = LocalSearchTool(args.dataset_dir / "wiki_index.sqlite")
    py_tool = PythonSandboxTool()
    items = load_all_items(args.dataset_dir, limit_per_block=args.limit_per_block)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"{args.model_name}__{args.quant}__{args.backend}.jsonl"

    # Retomada automatica por ID: reaproveita itens ja avaliados sem repetir inferencia
    done_ids: set[str] = set()
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass
    if done_ids:
        print(f"[RESUME] {len(done_ids)} itens ja concluidos em {out_file.name}; continuando do restante.")

    with out_file.open("a", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            if it["id"] in done_ids:
                continue
            rec = run_item_live(args.endpoint, it, search_tool, py_tool)
            rec.update({"model": args.model_name, "quant": args.quant, "backend": args.backend, "is_mock": False})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(items):
                print(f"[{i}/{len(items)}] {args.model_name} {args.quant} ({args.backend}) | EM={rec['em']} | {rec['tok_s']} tok/s", flush=True)
    print(f"[OK] Logs salvos em {out_file}")


if __name__ == "__main__":
    main()
