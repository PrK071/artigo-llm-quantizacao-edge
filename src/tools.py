"""
Ferramentas locais deterministicas para o Harness do Artigo 1:
1. LocalSearchTool: busca BM25 sobre indice SQLite FTS5.
2. PythonSandboxTool: execucao isolada em subprocess sem estado persistente,
   com timeout estrito e teto de tamanho (2.000 caracteres).
3. Parser de tags (<search>, <python>, <answer>) com detector de quebra de sintaxe.
"""

from __future__ import annotations

import re
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ParsedAction:
    kind: str  # "search", "python", "answer", "malformed", "none"
    payload: str
    malformed_tag: bool = False


class LocalSearchTool:
    def __init__(self, db_path: Path, top_k: int = 3) -> None:
        self.db_path = db_path
        self.top_k = top_k

    @staticmethod
    def _sanitize_fts_query(query: str) -> str:
        tokens = re.findall(r"[0-9A-Za-zÀ-ÿ]+", query)
        if not tokens:
            return ""
        return " OR ".join(f'"{t}"' for t in tokens[:12])

    def search(self, query: str) -> str:
        fts_q = self._sanitize_fts_query(query)
        if not fts_q:
            return "[SEARCH_EMPTY] Consulta sem termos validos."
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        try:
            rows = cur.execute(
                "SELECT title, body FROM docs_fts WHERE docs_fts MATCH ? ORDER BY bm25(docs_fts) LIMIT ?",
                (fts_q, self.top_k),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            return f"[SEARCH_ERROR] {exc}"
        finally:
            conn.close()
        if not rows:
            return "[SEARCH_NO_RESULTS] Nenhum documento encontrado."
        chunks = [f"[{i+1}] {title}: {body}" for i, (title, body) in enumerate(rows)]
        return "\n".join(chunks)


class PythonSandboxTool:
    def __init__(self, timeout_sec: float = 5.0, max_chars: int = 2000) -> None:
        self.timeout_sec = timeout_sec
        self.max_chars = max_chars

    def execute(self, code: str) -> str:
        if len(code) > self.max_chars:
            return f"[PYTHON_REJECTED] Codigo excede limite de {self.max_chars} caracteres."
        blocked = ["import os", "import subprocess", "import shutil", "open(", "__import__", "socket", "urllib", "requests"]
        low = code.lower()
        for b in blocked:
            if b in low:
                return f"[PYTHON_BLOCKED] Operacao nao permitida no sandbox: {b}"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
            )
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if proc.returncode != 0:
                return f"[PYTHON_ERROR] {err[:400]}"
            return out[:600] if out else "[PYTHON_OK_NO_STDOUT]"
        except subprocess.TimeoutExpired:
            return f"[PYTHON_TIMEOUT] Excedeu {self.timeout_sec}s."


def parse_model_action(text: str) -> ParsedAction:
    """
    Extrai acao estruturada do modelo e sinaliza explicitamente quebras de sintaxe
    (por exemplo, tag aberta sem fechamento '>' ou sem tag de fechamento correspondente).
    """
    for tag in ("search", "python", "answer"):
        m = re.search(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            return ParsedAction(kind=tag, payload=m.group(1).strip(), malformed_tag=False)

    # Detecta tags malformadas (ex.: "<search" sem ">" ou "<search>..." sem "</search>")
    if re.search(r"<(search|python|answer)\b", text, flags=re.IGNORECASE):
        return ParsedAction(kind="malformed", payload=text.strip(), malformed_tag=True)

    return ParsedAction(kind="none", payload=text.strip(), malformed_tag=False)
