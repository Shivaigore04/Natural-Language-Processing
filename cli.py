"""Command line interface.

  python cli.py add FILE_OR_FOLDER ...        add documents (only the new ones are processed)
  python cli.py ask "question" [--strategy adaptive]
  python cli.py compare "question"            top passages of every retrieval strategy
"""
import argparse
from pathlib import Path

from src.common import ROOT
from src.index import Store
from src.pipeline import Pipeline, format_result
from src.retrieve import STRATEGIES, search

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["add", "ask", "compare"])
    parser.add_argument("values", nargs="+")
    parser.add_argument("--strategy", default="adaptive", choices=STRATEGIES)
    parser.add_argument("--store", default=str(ROOT / "store"))
    args = parser.parse_args()
    store = Store.load(args.store)
    if args.command == "add":
        for value in args.values:
            path = Path(value)
            if path.is_dir():
                store.add_folder(path, report=print)
            else:
                print(store.add(path.name, path.read_bytes()))
        store.save(args.store)
    elif args.command == "ask":
        print(format_result(Pipeline(store).answer(args.values[0], args.strategy)))
    else:
        pipe = Pipeline(store)
        category = pipe.intent(args.values[0])
        for name in STRATEGIES:
            print(f"\n== {name}")
            for i in search(store, args.values[0], name, category, k=3):
                print(f"  {i} <{store.docs[store.chunks[i]['doc']]['name']}> {store.chunks[i]['text'][:120]}")

if __name__ == "__main__":
    main()
