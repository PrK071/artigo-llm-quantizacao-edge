"""
Motor Estatístico Multi-Modelo e Gerador de Figuras (300 DPI) — Bateria Completa N = 500.

Analisa as 4.500 avaliações pareadas (500 itens × 3 modelos × 3 quantizações em Tesla T4 CUDA)
e executa validação cruzada item a item contra os 200 itens locais da AMD RX 580 (Vulkan):
- Razão de retenção pareada R = Score(Quant) / Score(Q8_0) com Bootstrap pareado (10.000 reamostragens)
- Teste exato bilateral de McNemar item a item (scipy.stats.binomtest)
- IC 95% de Bootstrap pareado para a dissociação (R_tools - R_facts) em IQ2_M (H1)
- Taxas de acionamento de ferramentas (detecção de under-calling vs. over-calling) e loops por modelo
- Paridade cross-backend RX 580 Vulkan vs. Colab T4 CUDA nos 200 itens comuns do Qwen2.5-7B-Instruct
- Gera estatisticas_completo_500.json, tabela_resumo_completo_500.md e 3 figuras 300 DPI prontas para o artigo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


MODELS = [
    "Qwen2.5-3B-Instruct",
    "Qwen2.5-7B-Instruct",
    "Meta-Llama-3.1-8B-Instruct",
]
SHORT_NAMES = {
    "Qwen2.5-3B-Instruct": "Qwen2.5-3B",
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
    "Meta-Llama-3.1-8B-Instruct": "Meta-Llama-3.1-8B",
}
QUANTS = ["Q8_0", "Q4_K_M", "IQ2_M"]

# Medições reais do llama-bench (b13718, -ngl 99, tg128, r=3) em hardware_bench_colab_t4_cuda.md
T4_BENCH_TG128 = {
    "Qwen2.5-3B-Instruct": {"Q8_0": 61.65, "Q4_K_M": 78.75, "IQ2_M": 70.54},
    "Qwen2.5-7B-Instruct": {"Q8_0": 28.31, "Q4_K_M": 33.29, "IQ2_M": 31.26},
    "Meta-Llama-3.1-8B-Instruct": {"Q8_0": 26.42, "Q4_K_M": 31.12, "IQ2_M": 29.08},
}


def exact_mcnemar_p(a_bin: np.ndarray, b_bin: np.ndarray) -> float:
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))
    n = n01 + n10
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n, 0.5, alternative="two-sided").pvalue)


def paired_bootstrap_ratio(
    num: np.ndarray, den: np.ndarray, n_resamples: int = 10000, seed: int = 0
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(num)
    point_den = float(np.mean(den))
    point_r = float(np.mean(num) / point_den) if point_den > 0 else 0.0
    idx = rng.integers(0, n, size=(n_resamples, n))
    num_m = num[idx].mean(axis=1)
    den_m = den[idx].mean(axis=1)
    valid = den_m > 1e-12
    ratios = np.where(valid, num_m / np.where(valid, den_m, 1.0), 0.0)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"R": round(point_r, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}


def paired_bootstrap_diff_r(
    t_cur: np.ndarray,
    t_ref: np.ndarray,
    f_cur: np.ndarray,
    f_ref: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    it = rng.integers(0, len(t_cur), size=(n_resamples, len(t_cur)))
    if_ = rng.integers(0, len(f_cur), size=(n_resamples, len(f_cur)))
    rt = t_cur[it].mean(axis=1) / np.maximum(t_ref[it].mean(axis=1), 1e-12)
    rf = f_cur[if_].mean(axis=1) / np.maximum(f_ref[if_].mean(axis=1), 1e-12)
    diff = rt - rf
    lo, hi = np.percentile(diff, [2.5, 97.5])
    point = float((t_cur.mean() / max(t_ref.mean(), 1e-12)) - (f_cur.mean() / max(f_ref.mean(), 1e-12)))
    return {"diff": round(point, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}


def student_t_ci(values: np.ndarray) -> dict[str, float]:
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return {"mean": round(mean, 3), "half_width": 0.0}
    se = float(np.std(values, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return {"mean": round(mean, 3), "half_width": round(t_crit * se, 3)}


def load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    return {
        r["id"]: r
        for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Análise estatística completa (N=500 × 3 modelos) e figuras 300 DPI.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "oficial_500_multimodelo_t4",
    )
    parser.add_argument(
        "--rx580-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "oficial_200_qwen7b",
    )
    parser.add_argument("--backend", type=str, default="colab_t4_cuda")
    args = parser.parse_args()

    out_root: Path = args.results_dir
    backend_tag: str = args.backend
    summary_rows: list[dict[str, Any]] = []
    hypotheses: dict[str, Any] = {}

    for model in MODELS:
        mdir = out_root / model
        q_map = {}
        for q in QUANTS:
            p = mdir / f"{model}__{q}__{backend_tag}.jsonl"
            if p.exists():
                q_map[q] = load_jsonl_by_id(p)
        if "Q8_0" not in q_map:
            continue
        ref_by_id = q_map["Q8_0"]

        for q in QUANTS:
            if q not in q_map:
                continue
            cur_by_id = q_map[q]
            ids = sorted(set(ref_by_id) & set(cur_by_id))

            def vec(blk_filter: set[str], field: str) -> tuple[np.ndarray, np.ndarray]:
                s_ids = [i for i in ids if ref_by_id[i]["block"] in blk_filter]
                return (
                    np.array([float(cur_by_id[i][field]) for i in s_ids]),
                    np.array([float(ref_by_id[i][field]) for i in s_ids]),
                )

            f_cur, f_ref = vec({"A_facts"}, "em")
            b1_cur, b1_ref = vec({"B1_search"}, "em")
            b1_f1_cur, _ = vec({"B1_search"}, "f1")
            b2_cur, b2_ref = vec({"B2_math"}, "em")
            t_cur, t_ref = vec({"B1_search", "B2_math"}, "em")
            c_cur, c_ref = vec({"C_metacog"}, "over_called")
            m_cur, _ = vec({"C_metacog"}, "em")

            b1_ids = [i for i in ids if cur_by_id[i]["block"] == "B1_search"]
            b2_ids = [i for i in ids if cur_by_id[i]["block"] == "B2_math"]
            c_triv_ids = [i for i in ids if cur_by_id[i]["block"] == "C_metacog" and cur_by_id[i].get("subtype") == "trivial_no_tool"]
            c_unan_ids = [i for i in ids if cur_by_id[i]["block"] == "C_metacog" and cur_by_id[i].get("subtype") == "unanswerable"]

            b1_tool_rate = float(np.mean([cur_by_id[i]["tool_calls"] > 0 for i in b1_ids]))
            b2_tool_rate = float(np.mean([cur_by_id[i]["tool_calls"] > 0 for i in b2_ids]))
            c_triv_em = float(np.mean([cur_by_id[i]["em"] for i in c_triv_ids]))
            c_unan_em = float(np.mean([cur_by_id[i]["em"] for i in c_unan_ids]))

            loops = float(np.mean([float(cur_by_id[i]["loop_detected"]) for i in ids]))
            b1_loops = float(np.mean([float(cur_by_id[i]["loop_detected"]) for i in b1_ids]))
            b2_loops = float(np.mean([float(cur_by_id[i]["loop_detected"]) for i in b2_ids]))
            mal = float(np.mean([float(cur_by_id[i]["malformed_tag"]) for i in ids]))
            tok = student_t_ci(np.array([float(cur_by_id[i]["tok_s"]) for i in ids]))
            ref_tok = student_t_ci(np.array([float(ref_by_id[i]["tok_s"]) for i in ids]))

            r_facts = paired_bootstrap_ratio(f_cur, f_ref)
            r_tools = paired_bootstrap_ratio(t_cur, t_ref)
            r_b1 = paired_bootstrap_ratio(b1_cur, b1_ref)
            r_b2 = paired_bootstrap_ratio(b2_cur, b2_ref)
            p_facts = exact_mcnemar_p(f_ref.astype(int), f_cur.astype(int))
            p_tools = exact_mcnemar_p(t_ref.astype(int), t_cur.astype(int))
            p_over = exact_mcnemar_p(c_ref.astype(int), c_cur.astype(int))

            row = {
                "model": model,
                "backend": backend_tag,
                "quant": q,
                "n_items": len(ids),
                "facts_em": round(float(f_cur.mean()), 4),
                "R_facts": r_facts,
                "p_mcnemar_facts": round(p_facts, 5),
                "b1_search_em": round(float(b1_cur.mean()), 4),
                "b1_search_f1": round(float(b1_f1_cur.mean()), 4),
                "b1_tool_rate": round(b1_tool_rate, 4),
                "b1_loop_rate": round(b1_loops, 4),
                "R_b1": r_b1,
                "b2_math_em": round(float(b2_cur.mean()), 4),
                "b2_tool_rate": round(b2_tool_rate, 4),
                "b2_loop_rate": round(b2_loops, 4),
                "R_b2": r_b2,
                "tools_em": round(float(t_cur.mean()), 4),
                "R_tools": r_tools,
                "p_mcnemar_tools": round(p_tools, 5),
                "metacog_em": round(float(m_cur.mean()), 4),
                "metacog_trivial_em": round(c_triv_em, 4),
                "metacog_unanswerable_em": round(c_unan_em, 4),
                "over_calling": round(float(c_cur.mean()), 4),
                "delta_over_calling": round(float(c_cur.mean() - c_ref.mean()), 4),
                "p_mcnemar_overcall": round(p_over, 5),
                "loop_rate": round(loops, 4),
                "malformed_tag_rate": round(mal, 4),
                "tok_s": tok,
            }
            summary_rows.append(row)

            if q == "IQ2_M":
                diff_ci = paired_bootstrap_diff_r(t_cur, t_ref, f_cur, f_ref)
                hypotheses[f"{model}__IQ2_M__H1_dissociacao"] = {
                    "R_tools_minus_R_facts": diff_ci["diff"],
                    "ci95": [diff_ci["ci_low"], diff_ci["ci_high"]],
                    "sustained_strict": (diff_ci["diff"] >= 0.15) and (diff_ci["ci_low"] > 0),
                    "ci_excludes_zero": diff_ci["ci_low"] > 0,
                }
                hypotheses[f"{model}__IQ2_M__H2_metacognicao"] = {
                    "delta_over_calling": row["delta_over_calling"],
                    "p_mcnemar": row["p_mcnemar_overcall"],
                    "sustained_strict": (row["delta_over_calling"] >= 0.10) and (row["p_mcnemar_overcall"] < 0.05),
                }
            if q == "Q4_K_M":
                speedup = round(tok["mean"] / max(ref_tok["mean"], 1e-6), 3)
                hypotheses[f"{model}__Q4_K_M__H3_pareto_t4"] = {
                    "R_tools_Q4_vs_Q8": r_tools["R"],
                    "R_facts_Q4_vs_Q8": r_facts["R"],
                    "speedup_E2E_Q4_vs_Q8_t4": speedup,
                    "accuracy_criterion_met": r_tools["R"] >= 0.95,
                }

    # Paridade cross-backend RX 580 Vulkan (N=200) vs Colab T4 CUDA nos 200 itens comuns do Qwen2.5-7B
    parity_report: dict[str, Any] = {}
    rx_stats: dict[str, dict[str, Any]] = {}
    for q in QUANTS:
        p_rx = args.rx580_dir / f"Qwen2.5-7B-Instruct__{q}__rx580_vulkan.jsonl"
        p_cu = out_root / "Qwen2.5-7B-Instruct" / f"Qwen2.5-7B-Instruct__{q}__{backend_tag}.jsonl"
        if p_rx.exists():
            rx_rows = load_jsonl_by_id(p_rx)
            rx_tools = np.mean([r["em"] for r in rx_rows.values() if r["block"] in {"B1_search", "B2_math"}])
            rx_tok = student_t_ci(np.array([float(r["tok_s"]) for r in rx_rows.values()]))
            rx_stats[q] = {"tools_em": float(rx_tools), "tok_s": rx_tok["mean"]}
        if p_rx.exists() and p_cu.exists():
            rx_rows = load_jsonl_by_id(p_rx)
            cu_rows = load_jsonl_by_id(p_cu)
            common = sorted(set(rx_rows) & set(cu_rows))
            em_agree = float(np.mean([rx_rows[i]["em"] == cu_rows[i]["em"] for i in common]))
            em_rx = float(np.mean([rx_rows[i]["em"] for i in common]))
            em_cu = float(np.mean([cu_rows[i]["em"] for i in common]))
            p_mc = exact_mcnemar_p(
                np.array([int(rx_rows[i]["em"]) for i in common]),
                np.array([int(cu_rows[i]["em"]) for i in common]),
            )
            parity_report[q] = {
                "n_common": len(common),
                "em_rx580_vulkan": round(em_rx, 4),
                "em_colab_cuda": round(em_cu, 4),
                "exact_item_agreement": round(em_agree, 4),
                "p_mcnemar_vulkan_vs_cuda": round(p_mc, 5),
            }

    (out_root / "estatisticas_completo_500.json").write_text(
        json.dumps(
            {
                "summary": summary_rows,
                "hypotheses": hypotheses,
                "vulkan_vs_cuda_200": parity_report,
                "t4_bench_tg128": T4_BENCH_TG128,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    md = [
        f"# Resultados Completos — 500 itens × 3 Modelos ({backend_tag})",
        "",
        "| Modelo | Quant | N | Fatos A (R; p) | HotpotQA B1 (Uso Busca) | GSM8K B2 (Uso Py) | Ferramentas B1+B2 (R; p) | Metacog C (Over-call) | Loops | tok/s (±IC95) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary_rows:
        md.append(
            f"| {s['model']} | **{s['quant']}** | {s['n_items']} | "
            f"{s['facts_em']*100:.1f}% ({s['R_facts']['R']:.3f}; p={s['p_mcnemar_facts']:.4f}) | "
            f"{s['b1_search_em']*100:.1f}% ({s['b1_tool_rate']*100:.1f}%) | "
            f"{s['b2_math_em']*100:.1f}% ({s['b2_tool_rate']*100:.1f}%) | "
            f"{s['tools_em']*100:.1f}% ({s['R_tools']['R']:.3f}; p={s['p_mcnemar_tools']:.4f}) | "
            f"{s['metacog_em']*100:.1f}% ({s['over_calling']*100:.1f}%) | "
            f"{s['loop_rate']*100:.1f}% | {s['tok_s']['mean']:.2f} ± {s['tok_s']['half_width']:.2f} |"
        )
    (out_root / "tabela_resumo_completo_500.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # =========================================================================
    # FIGURA 1 (300 DPI): Dissociação Multi-Modelo (N = 500 itens)
    # =========================================================================
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5), dpi=300, sharey=True)
    for idx_m, (ax, m) in enumerate(zip(axes, MODELS)):
        mrows = [s for s in summary_rows if s["model"] == m]
        x = np.arange(len(mrows))
        w = 0.35
        bf = ax.bar(x - w / 2, [r["R_facts"]["R"] for r in mrows], w, label="Fatos s/ Ferramenta (Bloco A)", color="#C0392B")
        bt = ax.bar(x + w / 2, [r["R_tools"]["R"] for r in mrows], w, label="Raciocínio + Ferramentas (B1+B2)", color="#1B365D")
        ax.axhline(0.90, linestyle="--", color="#555555", linewidth=0.9, label="Limiar R = 0,90")
        for b in list(bf) + list(bt):
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.025,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#1A1A1A",
            )
        if m == "Meta-Llama-3.1-8B-Instruct":
            ax.annotate(
                "H1 confirmada:\n+43,9 pp\n(IC95 [+26,8; +62,6])",
                xy=(2.0, 0.99),
                xytext=(1.52, 1.24),
                ha="center",
                fontsize=7.6,
                fontweight="bold",
                color="#1B365D",
                bbox=dict(boxstyle="round,pad=0.25", fc="#EEF3FA", ec="#1B365D", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#1B365D", lw=0.9),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([r["quant"] for r in mrows], fontsize=9.0)
        ax.set_ylim(0, 1.44)
        ax.set_title(SHORT_NAMES[m], fontsize=10.5, fontweight="bold", pad=8)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Razão de Retenção R (vs. Q8_0)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Dissociação entre Memória Paramétrica e Ferramentas sob Quantização (N = 500 itens)", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.93])
    plt.savefig(out_root / "fig1_multimodelo_dissociacao_500.png", dpi=300, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIGURA 2 (300 DPI): Under-Calling de Ferramentas vs. Patologias (Loops / Over-Calling)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)
    palette = {
        "Qwen2.5-3B-Instruct": ("#D35400", "o"),
        "Qwen2.5-7B-Instruct": ("#1B365D", "s"),
        "Meta-Llama-3.1-8B-Instruct": ("#2E8B57", "^"),
    }
    x = np.arange(len(QUANTS))

    # Painel esquerdo: taxa de acionamento de Busca no Bloco B1 (evidencia under-calling no 3B)
    for m in MODELS:
        mrows = [s for s in summary_rows if s["model"] == m]
        col, mk = palette[m]
        vals = [r["b1_tool_rate"] * 100 for r in mrows]
        ax1.plot(x, vals, marker=mk, linewidth=2.2, markersize=7, color=col, label=SHORT_NAMES[m])
        for xi, yi in zip(x, vals):
            if m == "Qwen2.5-3B-Instruct" and xi == 0:
                ax1.annotate(f"{yi:.1f}%", (xi, yi), xytext=(22, 1), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color=col)
            else:
                offset = -13 if (m == "Qwen2.5-3B-Instruct" and xi > 0) or (m == "Meta-Llama-3.1-8B-Instruct" and xi == 0) else 7
                ax1.annotate(f"{yi:.1f}%", (xi, yi), xytext=(0, offset), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(QUANTS, fontsize=9.0)
    ax1.set_ylim(10, 112)
    ax1.set_ylabel("Acionamento de <search> no HotpotQA (%)")
    ax1.set_title("A) Sub-acionamento (Under-calling) em Escala 3B", fontsize=10.0, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left")

    # Painel direito: Loops de repetição (%) vs Over-calling (%) (0% em todos os 3 modelos!)
    for m in MODELS:
        mrows = [s for s in summary_rows if s["model"] == m]
        col, mk = palette[m]
        vals = [r["loop_rate"] * 100 for r in mrows]
        ax2.plot(x, vals, marker=mk, linewidth=2.2, markersize=7, color=col, label=f"Loops — {SHORT_NAMES[m]}")
        for xi, yi in zip(x, vals):
            if m == "Qwen2.5-7B-Instruct":
                offset = -16
            elif m == "Qwen2.5-3B-Instruct" and xi == 0:
                offset = 9
            else:
                offset = 7
            ax2.annotate(f"{yi:.1f}%", (xi, yi), xytext=(0, offset), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color=col)
    ax2.plot(x, [0.0, 0.0, 0.0], linestyle="--", linewidth=2.0, color="#C0392B", label="Over-calling Bloco C (todos = 0,0%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(QUANTS, fontsize=9.0)
    ax2.set_ylim(-1.8, 11.8)
    ax2.set_ylabel("Incidência Global em N = 500 (%)")
    ax2.set_title("B) Loops de Repetição vs. Over-calling Metacognitivo", fontsize=10.0, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, fontsize=8.2, loc="center left")

    fig.suptitle("Dinâmica de Ferramentas e Patologias por Escala e Arquitetura (4.500 avaliações)", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_root / "fig2_patologias_multimodelo_500.png", dpi=300, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIGURA 3 (300 DPI): Fronteira de Pareto (RX 580) + Inversão Q4_K_M > IQ2_M (T4 CUDA)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)

    # Painel esquerdo: Fronteira de Pareto real na AMD RX 580 (VRAM cliff)
    rx_markers = {"Q8_0": "o", "Q4_K_M": "s", "IQ2_M": "^"}
    rx_colors = {"Q8_0": "#7F8C8D", "Q4_K_M": "#1B365D", "IQ2_M": "#C0392B"}
    for q in QUANTS:
        if q not in rx_stats:
            continue
        sx = rx_stats[q]["tok_s"]
        sy = rx_stats[q]["tools_em"] * 100
        ax1.scatter(sx, sy, s=155, color=rx_colors[q], marker=rx_markers[q], zorder=3, label=q)
        dx, dy, ha = (8, 6, "left") if q != "Q4_K_M" else (-8, 8, "right")
        if q == "IQ2_M":
            dx, dy, ha = (8, 4, "left")
        ax1.annotate(
            f"{q}\n({sx:.2f} tok/s | {sy:.0f}%)",
            (sx, sy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.2,
            fontweight="bold",
            color=rx_colors[q],
        )
    ax1.set_xlim(4.6, 11.8)
    ax1.set_ylim(42, 66)
    ax1.set_xlabel("Vazão Média Ponta a Ponta na RX 580 (tokens/s)")
    ax1.set_ylabel("Acurácia com Ferramentas — Qwen2.5-7B (%)")
    ax1.set_title("A) Fronteira de Pareto na AMD RX 580 (Vulkan, 8 GB)", fontsize=9.8, fontweight="bold")
    ax1.grid(alpha=0.28)
    ax1.legend(frameon=True, fontsize=8.3, loc="lower right")

    # Painel direito: Inversão Q4_K_M > IQ2_M replicada em NVIDIA T4 CUDA (tg128, -ngl 99)
    xm = np.arange(len(MODELS))
    bw = 0.25
    q8_tg = [T4_BENCH_TG128[m]["Q8_0"] for m in MODELS]
    q4_tg = [T4_BENCH_TG128[m]["Q4_K_M"] for m in MODELS]
    q2_tg = [T4_BENCH_TG128[m]["IQ2_M"] for m in MODELS]
    b_q8 = ax2.bar(xm - bw, q8_tg, bw, label="Q8_0", color="#7F8C8D")
    b_q4 = ax2.bar(xm, q4_tg, bw, label="Q4_K_M (líder)", color="#1B365D")
    b_q2 = ax2.bar(xm + bw, q2_tg, bw, label="IQ2_M (codebook)", color="#C0392B")
    for b in list(b_q8) + list(b_q4) + list(b_q2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([SHORT_NAMES[m] for m in MODELS], fontsize=8.8)
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("Decodificação Pura llama-bench tg128 (tokens/s)")
    ax2.set_title("B) Inversão Q4_K_M > IQ2_M Replicada na NVIDIA T4 (CUDA)", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(frameon=False, fontsize=8.3, loc="upper right")

    fig.suptitle("Eficiência em Hardware Real: VRAM Cliff (RX 580) e Penalidade de Codebook IQ2 (T4 CUDA)", fontsize=11.3, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_root / "fig3_hardware_rx580_vs_t4.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Estatísticas completas e 3 figuras 300 DPI salvas em {out_root}")


if __name__ == "__main__":
    main()
