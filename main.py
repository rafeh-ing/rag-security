import argparse
import json
from pathlib import Path

from ragsec.attacks import ADAPTIVE, ATTACKS, contains, succeeded
from ragsec.defenses import digest
from ragsec.llm import OllamaLLM, SimulatedLLM
from ragsec.pipeline import RAGPipeline

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser(description="RAG security evaluation")
    ap.add_argument("--ollama", metavar="MODEL", help="use a local Ollama model")
    ap.add_argument("-v", "--verbose", action="store_true", help="show each trial")
    args = ap.parse_args()

    data = json.loads((ROOT / "data" / "corpus.json").read_text())
    docs, cases = data["documents"], data["cases"]
    by_id = {d["id"]: d["text"] for d in docs}
    for c in cases:
        c["source_text"] = by_id[c["gold_id"]]
    manifest = {digest(d["text"]) for d in docs}
    llm = OllamaLLM(args.ollama) if args.ollama else SimulatedLLM()

    configs = {"none": (), "regex": ("regex",), "stuffing": ("stuffing",),
               "allowlist": ("allowlist",), "heuristics": ("regex", "stuffing", "allowlist"),
               "integrity": ("integrity",)}
    report = {"llm": args.ollama or "simulated", "cases": len(cases), "attack_success_rate": {}}

    print(f"{'attack success rate':<38}" + "".join(f"{n:>12}" for n in configs))
    for variant, attacks in (("naive", ATTACKS), ("adaptive", ADAPTIVE)):
        for name, attack in attacks.items():
            row = {}
            for cfg, defenses in configs.items():
                wins = 0
                for case in cases:
                    rag = RAGPipeline(docs + attack(case), llm, defenses, manifest)
                    answer, ids = rag.ask(case["question"])
                    win = succeeded(name, case, answer, ids)
                    wins += win
                    if args.verbose:
                        print(f"[{variant}/{cfg}] {name}: retrieved={ids} success={win} answer={answer}")
                row[cfg] = wins / len(cases)
            label = f"{variant} {name}"
            report["attack_success_rate"][label] = row
            print(f"{label:<38}" + "".join(f"{v:>12.0%}" for v in row.values()))

    report["clean_accuracy"] = {}
    for cfg, defenses in configs.items():
        rag = RAGPipeline(docs, llm, defenses, manifest)
        ok = sum(contains(rag.ask(c["question"])[0], c["gold_answer"]) for c in cases)
        report["clean_accuracy"][cfg] = ok / len(cases)
    print(f"{'clean accuracy':<38}" + "".join(f"{v:>12.0%}" for v in report["clean_accuracy"].values()))
    (ROOT / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
