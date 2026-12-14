"""The 41 clause categories of CUAD, with the phrases used to TRAIN the intent classifier.

The evaluation questions in prepare_data.py are worded differently on purpose.
"""
import csv
from pathlib import Path

PHRASES = {
 "Document Name": ["title of the contract", "name of this agreement", "what the document is called"],
 "Parties": ["parties to the agreement", "who signed the contract", "contracting entities", "who the agreement is between"],
 "Agreement Date": ["agreement date", "date the contract was signed", "date of execution", "when it was entered into"],
 "Effective Date": ["effective date", "when the contract takes effect", "commencement date", "start date of the agreement"],
 "Expiration Date": ["expiration date", "when the initial term ends", "term of the agreement", "end date of the contract"],
 "Renewal Term": ["renewal term", "automatic renewal", "extension of the term", "how the contract renews"],
 "Notice Period To Terminate Renewal": ["notice to prevent renewal", "notice period to stop automatic renewal", "non-renewal notice"],
 "Governing Law": ["governing law", "choice of law", "which state's law applies", "applicable jurisdiction law"],
 "Most Favored Nation": ["most favored nation clause", "right to equally good terms as others", "most favoured pricing"],
 "Non-Compete": ["non-compete", "restriction on competing", "ban on competing business"],
 "Exclusivity": ["exclusivity", "exclusive dealing commitment", "sole supplier or exclusive rights"],
 "No-Solicit Of Customers": ["non-solicitation of customers", "restriction on approaching clients"],
 "Competitive Restriction Exception": ["exceptions to the competition restrictions", "carve-outs from exclusivity"],
 "No-Solicit Of Employees": ["non-solicitation of employees", "restriction on hiring the other side's staff", "no-hire clause"],
 "Non-Disparagement": ["non-disparagement", "duty not to speak badly of the other party"],
 "Termination For Convenience": ["termination for convenience", "ending the contract without cause", "right to cancel without a reason"],
 "Rofr/Rofo/Rofn": ["right of first refusal", "right of first offer", "right of first negotiation"],
 "Change Of Control": ["change of control", "what happens on a merger or acquisition", "consequences of a takeover"],
 "Anti-Assignment": ["assignment clause", "restriction on assigning the contract", "consent needed to transfer the agreement"],
 "Revenue/Profit Sharing": ["revenue sharing", "profit sharing", "royalty split between the parties"],
 "Price Restrictions": ["price restrictions", "limits on raising or lowering prices"],
 "Minimum Commitment": ["minimum commitment", "minimum purchase quantity", "minimum order obligation"],
 "Volume Restriction": ["volume restriction", "usage limit and extra fees", "cap on quantity used"],
 "Ip Ownership Assignment": ["assignment of intellectual property", "who owns newly created IP", "transfer of ownership of inventions"],
 "Joint Ip Ownership": ["joint ownership of intellectual property", "shared IP rights"],
 "License Grant": ["license grant", "licence given by one party to the other", "rights licensed"],
 "Non-Transferable License": ["non-transferable license", "whether the licence can be passed on"],
 "Affiliate License-Licensor": ["licence covering the licensor's affiliates", "affiliate IP of the licensor"],
 "Affiliate License-Licensee": ["licence extending to the licensee's affiliates", "sublicensee affiliates rights"],
 "Unlimited/All-You-Can-Eat-License": ["unlimited usage license", "enterprise wide licence"],
 "Irrevocable Or Perpetual License": ["perpetual license", "irrevocable licence"],
 "Source Code Escrow": ["source code escrow", "deposit of source code with a third party"],
 "Post-Termination Services": ["obligations after termination", "wind-down duties", "what happens after the contract ends"],
 "Audit Rights": ["audit rights", "right to inspect books and records", "checking the other party's accounts"],
 "Uncapped Liability": ["uncapped liability", "unlimited liability cases", "breaches with no liability limit"],
 "Cap On Liability": ["limitation of liability", "liability cap", "maximum damages recoverable"],
 "Liquidated Damages": ["liquidated damages", "termination fee", "pre-agreed damages"],
 "Warranty Duration": ["warranty period", "how long the warranty lasts", "duration of the guarantee"],
 "Insurance": ["insurance requirements", "required insurance coverage", "policies that must be maintained"],
 "Covenant Not To Sue": ["covenant not to sue", "promise not to challenge ownership"],
 "Third Party Beneficiary": ["third party beneficiary", "non-parties who can enforce rights"],
}
CATEGORIES = list(PHRASES)

# categories whose clauses state one comparable value
VALUE_CATEGORIES = ["Governing Law", "Agreement Date", "Effective Date", "Notice Period To Terminate Renewal",
                    "Renewal Term", "Warranty Duration", "Cap On Liability", "Expiration Date"]

def official_descriptions():
    """The dataset publisher's own description of each category (category_descriptions.csv from CUAD)."""
    by_name = {c.lower(): c for c in CATEGORIES}
    out = {}
    with open(Path(__file__).parent / "category_descriptions.csv", encoding="utf-8-sig") as f:
        for row in list(csv.reader(f))[1:]:
            name = by_name.get(row[0].split(":", 1)[1].strip().lower())
            if name:
                out[name] = row[1].split(":", 1)[1].strip()
    return out
