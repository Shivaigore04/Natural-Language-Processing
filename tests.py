"""End-to-end checks on documents the system has never seen (all invented for this test).

  python tests.py
"""
import io, tempfile

from docx import Document

from src.index import BM25, ExactIndex, IVFIndex, Store
from src.memory import Memory
from src.pipeline import Pipeline

SUPPLY = ("SUPPLY AGREEMENT\nThis Supply Agreement is made as of March 3, 2021 between Bluefin Robotics Inc. (\"Supplier\") "
          "and Harbor Retail LLC (\"Customer\").\n1. Term. This Agreement expires on March 2, 2024.\n"
          "2. Governing Law. This Agreement shall be governed by and construed in accordance with the laws of the State of {law}.\n"
          "3. Audit. Customer may inspect and audit the books and records of Supplier once per year on reasonable notice.\n"
          "4. Assignment. Neither party may assign this Agreement without the prior written consent of the other party.\n")

SCREENING = ("COLLABORATION AGREEMENT\nThis Collaboration Agreement is made as of April 14, 2020 (the \"Effective Date\") between "
             "Larkspur Biosciences Inc. and Tamarind Chemistry GmbH.\n1. Selection. Following the Selection Deadline, Larkspur will "
             "have no further rights with respect to any compound that is not a selected compound.\n")

def word_file(text):
    doc, buffer = Document(), io.BytesIO()
    for line in text.split("\n"):
        doc.add_paragraph(line)
    doc.save(buffer)
    return buffer.getvalue()

def main():
    store = Store()
    first = store.add("bluefin_supply.txt", SUPPLY.format(law="Ohio").encode())
    assert first["status"] == "added" and first["type"] == "supply", first
    assert first["jurisdiction"] == "Ohio" and first["date"] == "2021-03-03", first
    assert any("Bluefin" in p for p in first["parties"]), first
    before = store.vectors.copy()

    assert store.add("copy.txt", SUPPLY.format(law="Ohio").encode())["status"] == "duplicate"
    second = store.add("bluefin_supply_v2.docx", word_file(SUPPLY.format(law="Texas")))
    assert second["status"] == "near_duplicate", second
    assert (store.vectors[: len(before)] == before).all(), "adding a document must not recompute old vectors"

    ask = Pipeline(store).answer
    law = ask("Which law governs the supply agreement of Bluefin Robotics Inc.?")
    assert law["status"] == "conflicting" and "Ohio" in law["answer"] and "Texas" in law["answer"], law["answer"]
    parties = ask("Who are the parties to the supply agreement of Bluefin Robotics Inc.?")
    assert "Harbor Retail" in parties["answer"], parties["answer"]
    nothing = ask("What cover must a party insure itself for under the supply agreement of Bluefin Robotics Inc.?")
    assert nothing["status"] == "abstained", nothing["answer"]
    unknown = ask("What law governs the supply agreement of Nobody Corp?")
    assert unknown["status"] == "abstained", unknown["answer"]

    opened = ask("May the books and records be inspected and audited?")          # no contract named
    assert opened["status"] == "supported" and "audit" in opened["answer"].lower(), opened["answer"]
    # unrelated question that looks like a date clause and shares a word with a contract
    store.add("screening.txt", SCREENING.encode())
    deadline = ask("What is the submission deadline?")
    assert deadline["status"] == "abstained", deadline["answer"]
    far_off = ask("what is the boiling point of liquid nitrogen")
    assert far_off["status"] == "abstained", far_off["answer"]

    # memory: a follow-up gets the last contract, an unrelated question does not
    memory, pipeline = Memory(), Pipeline(store)
    memory.ask("Which law governs the supply agreement of Bluefin Robotics Inc.?", pipeline)
    assert memory.complete("And when does it end?", pipeline) == "When does the supply agreement of Bluefin Robotics Inc. end?"
    audit = memory.ask("And what about audit rights?", pipeline)
    assert "Bluefin" in memory.turns[-1]["understood"] and "audit" in audit["answer"].lower(), (memory.turns[-1], audit["answer"])
    for unrelated in ("What is the submission deadline?", "What time is it?", "And when is the exam?"):
        assert memory.ask(unrelated, pipeline)["status"] == "abstained" and not memory.turns[-1]["understood"], unrelated
    memory.ask("And the collaboration agreement of Larkspur Biosciences Inc.?", pipeline)      # same topic, other contract
    assert "Larkspur" in memory.contract and "audit" in memory.turns[-1]["understood"], memory.turns[-1]["understood"]
    memory.ask("How tall is it?", pipeline)
    assert memory.turns[-1]["unlinked"] and not memory.turns[-1]["understood"]
    assert len(memory.turns) == 7
    memory.clear()
    assert not memory.turns and not memory.contract
    memory.ask("And when does it end?", pipeline)
    assert not memory.turns[-1]["understood"], "nothing to refer to after clearing"

    with tempfile.TemporaryDirectory() as folder:
        store.save(folder)
        assert len(Store.load(folder).chunks) == len(store.chunks)

    index = BM25()
    for text in ("the supplier shall deliver goods", "this agreement is governed by Ohio law", "payment is due monthly"):
        index.add(text)
    assert index.search("Ohio law", 1)[0][0] == 1
    exact = ExactIndex(store.vectors).search(store.vectors[0], 1)
    assert IVFIndex(store.vectors, 2, 2).search(store.vectors[0], 1)[0][0] == exact[0][0] == 0
    print("all tests passed")

if __name__ == "__main__":
    main()
