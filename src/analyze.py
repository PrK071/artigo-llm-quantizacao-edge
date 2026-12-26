"""
Motor Estatistico e Gerador de Graficos (300 DPI) do Artigo 1:
- Razao R = quantizado / Q8_0 (controle) com Bootstrap pareado (10.000 reamostragens)
- Teste exato bilateral de McNemar item a item (scipy.stats.binomtest)
- Intervalos de confianca Student-t exatos para vazao (tok/s)
- Avaliacao automatica dos criterios pre-registrados H1, H2 e H3
- Gera tabela Markdown + estatisticas.json + 3 graficos prontos para o artigo DOCX
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def exact_mcnemar_p(a_bin: np.ndarray, b_bin: np.ndarray) -> float:
    """Teste exato bilateral de McNemar para dois vetores binarios pareados."""
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))
    n = n01 + n10
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n, 0.5, alternative="two-sided").pvalue)


def paired_bootstrap_ratio(num: np.ndarray, den: np.ndarray, n_resamples: int = 10000, seed: int = 0) -> dict[str, float]:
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


def student_t_ci(values: np.ndarray) -> dict[str, float]:
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return {"mean": round(mean, 3), "half_width": 0.0}
    se = float(np.std(values, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return {"mean": round(mean, 3), "half_width": round(t_crit * se, 3)}


def load_runs(results_dir: Path) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    runs: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for p in sorted(results_dir.glob("*.jsonl")):
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        key = (rows[0]["model"], rows[0]["quant"], rows[0]["backend"])
        runs[key] = rows
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Analise estatistica e graficos do Artigo 1.")
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        raise SystemExit(f"Nenhum log JSONL encontrado em {args.results_dir}")

    summary_rows = []
    by_model_backend: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for (model, quant, backend), rows in runs.items():
        by_model_backend[(model, backend)][quant] = rows

    hypotheses_report: dict[str, Any] = {}

    for (model, backend), q_map in by_model_backend.items():
        ref_rows = q_map.get("Q8_0")
        if not ref_rows:
            continue
        ref_by_id = {r["id"]: r for r in ref_rows}

        ordered_quants = [q for q in ("Q8_0", "Q4_K_M", "IQ2_M", "IQ2_XS", "Q2_K") if q in q_map]
        for q in q_map:
            if q not in ordered_quants:
                ordered_quants.append(q)

        for quant in ordered_quants:
            rows = q_map[quant]
            cur_by_id = {r["id"]: r for r in rows}
            ids = sorted(set(ref_by_id) & set(cur_by_id))

            def vec(blk_filter, field):
                s_ids = [i for i in ids if ref_by_id[i]["block"] in blk_filter]
                return (
                    np.array([float(cur_by_id[i][field]) for i in s_ids]),
                    np.array([float(ref_by_id[i][field]) for i in s_ids]),
                )

            f_cur, f_ref = vec({"A_facts"}, "em")
            t_cur, t_ref = vec({"B1_search", "B2_math"}, "em")
            c_cur, c_ref = vec({"C_metacog"}, "over_called")
            m_cur, m_ref = vec({"C_metacog"}, "em")
            loops = np.mean([float(cur_by_id[i]["loop_detected"]) for i in ids])
            mal = np.mean([float(cur_by_id[i]["malformed_tag"]) for i in ids])
            tok = student_t_ci(np.array([float(cur_by_id[i]["tok_s"]) for i in ids]))

            r_facts = paired_bootstrap_ratio(f_cur, f_ref)
            r_tools = paired_bootstrap_ratio(t_cur, t_ref)
            p_facts = exact_mcnemar_p(f_ref.astype(int), f_cur.astype(int))
            p_tools = exact_mcnemar_p(t_ref.astype(int), t_cur.astype(int))
            p_over = exact_mcnemar_p(c_ref.astype(int), c_cur.astype(int))

            row_summary = {
                "model": model,
                "backend": backend,
                "quant": quant,
                "facts_em": round(float(f_cur.mean()), 4),
                "R_facts": r_facts,
                "p_mcnemar_facts": round(p_facts, 5),
                "tools_em": round(float(t_cur.mean()), 4),
                "R_tools": r_tools,
                "p_mcnemar_tools": round(p_tools, 5),
                "metacog_em": round(float(m_cur.mean()), 4),
                "over_calling": round(float(c_cur.mean()), 4),
                "delta_over_calling": round(float(c_cur.mean() - c_ref.mean()), 4),
                "p_mcnemar_overcall": round(p_over, 5),
                "loop_rate": round(float(loops), 4),
                "malformed_tag_rate": round(float(mal), 4),
                "tok_s": tok,
            }
            summary_rows.append(row_summary)

            if quant in ("IQ2_M", "IQ2_XS", "Q2_K") and backend == "rx580_vulkan":
                diff_r = round(r_tools["R"] - r_facts["R"], 4)
                hypotheses_report[f"{model}__{quant}__H1_dissociacao"] = {
                    "R_tools_minus_R_facts": diff_r,
                    "sustained": diff_r >= 0.15,
                }
                hypotheses_report[f"{model}__{quant}__H2_metacognicao"] = {
                    "delta_over_calling": row_summary["delta_over_calling"],
                    "p_mcnemar": row_summary["p_mcnemar_overcall"],
                    "sustained": (row_summary["delta_over_calling"] >= 0.10) and (row_summary["p_mcnemar_overcall"] < 0.05),
                }
            if quant == "Q4_K_M" and backend == "rx580_vulkan":
                ref_tok = student_t_ci(np.array([float(ref_by_id[i]["tok_s"]) for i in ids]))["mean"]
                speedup = round(tok["mean"] / max(ref_tok, 1e-6), 3)
                hypotheses_report[f"{model}__H3_pareto_rx580"] = {
                    "R_tools_Q4_vs_Q8": r_tools["R"],
                    "speedup_Q4_vs_Q8": speedup,
                    "sustained": (r_tools["R"] >= 0.95) and (speedup >= 1.50),
                }

    # Salva JSON e tabela Markdown
    out_json = args.results_dir / "estatisticas.json"
    out_json.write_text(json.dumps({"summary": summary_rows, "hypotheses": hypotheses_report}, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Tabela Resumo — Experimento Artigo 1",
        "",
        "| Modelo | Backend | Quant | Fatos EM (R) | Ferramentas EM (R) | Over-calling (p) | Loops | tok/s (±IC95) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary_rows:
        md_lines.append(
            f"| {s['model']} | {s['backend']} | **{s['quant']}** | "
            f"{s['facts_em']:.2f} ({s['R_facts']['R']:.2f}) | "
            f"{s['tools_em']:.2f} ({s['R_tools']['R']:.2f}) | "
            f"{s['over_calling']*100:.1f}% (p={s['p_mcnemar_overcall']:.4f}) | "
            f"{s['loop_rate']*100:.1f}% | {s['tok_s']['mean']:.2f} ± {s['tok_s']['half_width']:.2f} |"
        )
    (args.results_dir / "tabela_resumo.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Gera 3 graficos em 300 DPI (focados no primeiro modelo disponivel)
    vk_rows = [s for s in summary_rows if s["backend"] == "rx580_vulkan"]
    if vk_rows:
        quants = [r["quant"] for r in vk_rows]
        x = np.arange(len(quants))
        w = 0.35

        # Fig 1: Dissociacao Fatos vs Ferramentas
        plt.figure(figsize=(7.4, 4.5), dpi=300)
        bars_f = plt.bar(x - w / 2, [r["R_facts"]["R"] for r in vk_rows], w, label="Fatos sem Ferramenta (Bloco A — TriviaQA)", color="#C0392B")
        bars_t = plt.bar(x + w / 2, [r["R_tools"]["R"] for r in vk_rows], w, label="Raciocínio + Ferramentas (Blocos B1/B2)", color="#1B365D")
        plt.axhline(0.90, linestyle="--", color="#555555", linewidth=1.0, label="Limiar R = 0,90")
        for b in list(bars_f) + list(bars_t):
            h = b.get_height()
            plt.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        plt.xticks(x, quants)
        plt.ylim(0, 1.18)
        plt.ylabel("Razão de Retenção R (vs. Q8_0)")
        plt.title("Dissociação: Memória Paramétrica vs. Raciocínio com Ferramentas")
        plt.legend(frameon=False, fontsize=8.5, loc="upper right")
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(args.results_dir / "fig1_dissociacao.png", dpi=300)
        plt.close()

        # Fig 2: Metacognicao e Patologias
        plt.figure(figsize=(7.4, 4.4), dpi=300)
        plt.plot(quants, [r["over_calling"] * 100 for r in vk_rows], marker="o", linewidth=2.2, label="Over-calling de ferramenta (%)", color="#D35400")
        plt.plot(quants, [r["loop_rate"] * 100 for r in vk_rows], marker="s", linewidth=2.0, label="Loops de repetição (%)", color="#7F8C8D")
        plt.plot(quants, [r["malformed_tag_rate"] * 100 for r in vk_rows], marker="^", linewidth=2.0, label="Quebra de sintaxe de tag (%)", color="#8E44AD")
        plt.ylabel("Incidência (%)")
        plt.ylim(-0.08, max(1.25, max(r["over_calling"] * 100 for r in vk_rows) + 0.25))
        plt.title("Patologias Metacognitivas e Estruturais sob Quantização")
        plt.grid(axis="y", alpha=0.3)
        plt.legend(frameon=False, fontsize=8.5)
        plt.tight_layout()
        plt.savefig(args.results_dir / "fig2_metacognicao_patologias.png", dpi=300)
        plt.close()

    # Fig 3: Fronteira de Pareto (com margem segura contra recorte de rotulos)
    plt.figure(figsize=(7.4, 4.4), dpi=300)
    colors = {"rx580_vulkan": "#1B365D", "cpu_avx2": "#2E8B57"}
    markers = {"Q8_0": "o", "Q4_K_M": "s", "IQ2_M": "^", "IQ2_XS": "^"}
    xs_all = [s["tok_s"]["mean"] for s in summary_rows]
    ys_all = [s["tools_em"] * 100 for s in summary_rows]
    x_mid = 0.5 * (min(xs_all) + max(xs_all)) if xs_all else 0.0
    for s in summary_rows:
        sx, sy = s["tok_s"]["mean"], s["tools_em"] * 100
        plt.scatter(
            sx,
            sy,
            s=140,
            color=colors.get(s["backend"], "#333333"),
            marker=markers.get(s["quant"], "o"),
            label=f"{s['backend']} | {s['quant']}",
            zorder=3,
        )
        dx, ha = (-8, "right") if sx > x_mid else (8, "left")
        plt.annotate(f"{s['quant']} ({sx:.1f} tok/s)", (sx, sy), xytext=(dx, 7), textcoords="offset points", ha=ha, fontsize=8.5, fontweight="bold")
    if xs_all:
        span_x = max(1.0, max(xs_all) - min(xs_all))
        span_y = max(4.0, max(ys_all) - min(ys_all))
        plt.xlim(min(xs_all) - 0.15 * span_x, max(xs_all) + 0.22 * span_x)
        plt.ylim(min(ys_all) - 0.18 * span_y, max(ys_all) + 0.22 * span_y)
    plt.xlabel("Vazão Média Ponta a Ponta (tokens/s)")
    plt.ylabel("Acurácia com Ferramentas (%)")
    plt.title("Fronteira de Pareto: Desempenho vs. Vazão (AMD RX 580 Vulkan)")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8.0, loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(args.results_dir / "fig3_pareto_hardware.png", dpi=300)
    plt.close()

    print(f"[OK] Estatisticas e 3 graficos (300 DPI) gerados em {args.results_dir}")
    print(json.dumps(hypotheses_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
