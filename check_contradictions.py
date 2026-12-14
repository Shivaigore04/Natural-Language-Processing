"""Does the system tell a real contradiction from an explained difference?  python check_contradictions.py

Small invented cases, one per kind named in the brief. Written by the AI: a functional check, not a benchmark.
"""
import json

from src.common import ROOT
from src.index import Store
from src.pipeline import Pipeline

HEAD = ("SUPPLY AGREEMENT\nThis Supply Agreement is made as of {date} between {a} (\"Supplier\") and {b} (\"Customer\").\n"
        "1. Products. Supplier shall sell and Customer shall buy the industrial sensors listed in Schedule A.\n"
        "2. Payment. Customer shall pay each invoice within forty five days of receipt.\n")
LAW = "3. Governing Law. This Agreement shall be governed by the laws of {x}.\n"
A, B = "Bluefin Robotics Inc.", "Harbor Retail LLC"
ASK_LAW = "Which law governs the supply agreement of Bluefin Robotics Inc.?"

def doc(clause, a=A, b=B, date="March 3, 2021"):
    return HEAD.format(date=date, a=a, b=b) + clause

CASES = [
 ("genuine contradiction", ASK_LAW, "conflicting",
  doc(LAW.format(x="the State of Ohio")), doc(LAW.format(x="the State of Texas"))),
 ("reporting period (later amendment)", ASK_LAW, "explained_difference",
  doc(LAW.format(x="the State of Ohio")),
  "AMENDMENT NO. 1\nThis Amendment No. 1 is made as of June 1, 2023 by Bluefin Robotics Inc. and amends the supply "
  "agreement between the same parties.\n1. Governing Law. This Agreement shall be governed by the laws of the State of Texas."),
 ("terminology (same value, other words)", ASK_LAW, "supported",
  doc(LAW.format(x="the PRC")), doc(LAW.format(x="China"))),
 ("scope (one clause covers only part of the deal)", ASK_LAW, "explained_difference",
  doc(LAW.format(x="the State of Ohio")),
  doc("3. Governing Law. Any dispute about intellectual property in the sensor software shall be governed by the "
      "laws of the State of Texas.")),
 ("entity (other parties)", ASK_LAW, "supported",
  doc(LAW.format(x="the State of Ohio")), doc(LAW.format(x="the State of Texas"), a="Cedar Optics Inc.", b="Delta Foods LLC")),
]

def main():
    results = []
    for name, question, expected, first, second in CASES:
        store = Store()
        store.add("first.txt", first.encode())
        store.add("second.txt", second.encode())
        answer = Pipeline(store).answer(question)
        results.append({"case": name, "expected": expected, "got": answer["status"],
                        "passed": answer["status"] == expected, "answer": answer["answer"],
                        "reasons": [c["reason"] for c in answer["conflicts"]]})
        print(f"{'PASS' if results[-1]['passed'] else 'FAIL'}  {name}: expected {expected}, got {answer['status']}\n"
              f"      {answer['answer']}")
    print(f"{sum(r['passed'] for r in results)}/{len(results)} passed")
    (ROOT / "results/contradiction_types.json").write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
