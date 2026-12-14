"""Conversation memory for follow-up questions such as "And when does it end?".

  session memory   every question of this chat with its answer (`turns`)
  state memory     what the chat is about now: last contract, last clause type, last complete question

A follow-up is rewritten into a complete question before it reaches the pipeline, so the pipeline itself does not
change and the user can see what was assumed. Memory is used only if the question points back AND, completed with the
contract, clearly asks about a clause type; "What is the submission deadline?" never gets a contract from memory.
"""
import re

from .common import CONFIG
from .retrieve import mentions, resolve

REFERENCE = re.compile(r"\bthe (?:[\w-]+ ){0,3}?agreement of (?:[A-Z0-9][\w&.'-]*,? ?(?:of |and |de )?)+")
OPENING = re.compile(r"^\s*(?:and|also|then|so|what about|how about)\b[\s,]*", re.I)
POINTER = re.compile(r"\b(?:it|(?:this|that|the same|the) (?:contract|agreement|document))\b(?! of\b)", re.I)
QUESTION = re.compile(r"^(?:what|which|who|whom|when|where|how|under|is|are|does|do|can|may|must|will|has|have)\b", re.I)

class Memory:
    def __init__(self):
        self.clear()

    def clear(self):
        self.turns = []                                                  # session memory
        self.contract, self.clause_type, self.question = "", "", ""      # state memory

    def reference(self, query, group, store):
        """Words that name this contract again, e.g. 'the supply agreement of Bluefin Robotics Inc.' ('' if none)."""
        found = REFERENCE.search(query)
        options = [found[0].strip(" ,")] if found else []
        for d in (store.docs[i] for i in group):
            options += [f"the {d['type']} agreement of {p}" for p in d["parties"]]
        return next((o for o in options if resolve(o, store) == [group]), "")

    def complete(self, query, pipeline):
        """The question to answer: unchanged, or completed from memory if it is a follow-up."""
        store, opening = pipeline.store, OPENING.match(query)
        rest = query[opening.end():].strip() if opening else query.strip()
        groups = resolve(query, store)
        if groups:
            # another contract, same topic: "And the supply agreement of Harbor Retail LLC?"
            words = re.findall(r"[a-z]+", re.sub(r"\b[A-Z0-9][\w&.'-]*", "", REFERENCE.sub("", rest)))
            named = self.reference(query, groups[0], store) if len(groups) == 1 else ""
            if opening and named and self.contract in self.question and not set(words) - {"for", "the", "of", "in", "with"}:
                return self.question.replace(self.contract, named) if self.contract else query
            return query
        if not self.contract or not resolve(self.contract, store) or mentions(rest):
            return query
        if POINTER.search(rest):
            full = POINTER.sub(lambda m: self.contract, rest, count=1)
        elif re.search(r"\bits\b", rest, re.I):
            full = re.sub(r"\bits\b", "the", rest, count=1, flags=re.I).rstrip("?. ") + f" under {self.contract}?"
        elif opening and QUESTION.match(rest):
            full = rest.rstrip("?. ") + f" under {self.contract}?"
        elif opening and rest:
            full = f"Is there anything on {rest.rstrip('?. ')} in {self.contract}?"
        else:
            return query
        # The clause type must fit the user's own words: adding the contract's name makes any question look like one
        # about contracts ("And when is the exam?"). "it" is read as "the contract" here.
        category, own_words = pipeline.intent(full), POINTER.sub("the contract", rest)
        if not category or pipeline.question_fit(own_words, category) < CONFIG["question_threshold"]:
            return query
        return full[0].upper() + full[1:]

    def ask(self, query, pipeline, strategy="adaptive"):
        """Answer a question using the memory, then remember it."""
        full = self.complete(query, pipeline)
        result = pipeline.answer(full, strategy)
        groups = resolve(full, pipeline.store)
        # points back, but could not be completed: the whole collection was searched, which the user must know
        unlinked = bool(self.contract and full == query and not groups and POINTER.search(query))
        if len(groups) == 1:
            self.contract = self.reference(full, groups[0], pipeline.store)
            self.clause_type, self.question = result.get("intent", ""), full
        elif groups or mentions(full):                                   # several contracts or an unknown one: "it" is unclear
            self.contract, self.clause_type, self.question = "", "", ""
        self.turns.append({"query": query, "understood": full if full != query else "",
                           "unlinked": unlinked, "result": result})
        return result
