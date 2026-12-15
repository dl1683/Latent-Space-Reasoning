"""Public synthetic development worlds for native contextual embedding tests.

Each independent world is one complete corpus, with two permutations of
a shared shipping network. No question determines document membership,
span order, or the network. Use all questions and all records per world.
"""
from hashlib import sha256
import json


def world(seed):
    """Return canonical sources and separate (question, supports, answer) cases."""
    cargo = "tea silk glass wool rice copper coffee cocoa".split()
    ships = "Lark Coral Mica Nimbus Willow Beacon Cedar Fern".split()
    depots = "Brook Ridge Vale Marsh Pine Lake Grove Cove".split()
    cities = "Lima Bern Oslo Rome Perth Leeds Lyon Delft".split()

    def permute(role, names):
        return sorted(names, key=lambda n: sha256(f"{seed}/{role}/{n}".encode()).digest())

    loads = permute("load", ships)
    docks = permute("dock", depots)
    hubs = permute("hub", cities)
    data = {}

    def add(text):
        raw = text.encode()
        key = sha256(raw).hexdigest()
        data[key] = raw
        return key

    manifests = {x: add(f"Manifest {seed}. The {x} consignment travels on {ship}.")
                 for x, ship in zip(cargo, loads, strict=True)}
    berths = {s: add(f"Berthing notice {seed}. {s} unloads at {dock} depot.")
              for s, dock in zip(ships, docks, strict=True)}
    dispatch = {d: add(f"Dispatch {seed}. Freight from {d} depot goes to {city}.")
                for d, city in zip(depots, hubs, strict=True)}
    cases = []
    for item, ship in zip(cargo, loads, strict=True):
        depot = docks[ships.index(ship)]
        gold = {manifests[item], berths[ship], dispatch[depot]}
        cases.append((f"At which depot is the {item} consignment unloaded? Give only its name.",
                      {manifests[item], berths[ship]}, depot))
        cases.append((f"Which city receives the {item} consignment?", gold, hubs[depots.index(depot)]))
    return dict(sorted(data.items())), cases


def tokens(tok, text, *, query=False):
    system = ("Given a question, retrieve relevant passages that answer the question."
              if query else "Represent the user's input.")
    messages = [{"role": role, "content": [{"type": "text", "text": value}]}
                for role, value in (("system", system), ("user", text))]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(prompt, return_token_type_ids=False)["input_ids"]


def freeze(tok, seed):
    data, cases = world(seed)
    records = [tokens(tok, raw.decode()) for raw in data.values()]
    queries = [tokens(tok, q, query=True) for q, _, _ in cases]
    payload = [list(data), records, queries, [(q, sorted(g), a) for q, g, a in cases]]
    digest = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    return records, queries, digest

FROZEN = {
    17: "7da5bd3597faf51509d567b4c961b128bd7d8768d2b3d8525f7863c3ae980f2c",
    43: "0d1f358ea817e610506489294e598d2e2251f46bce520415181d7f32a998bd1d",
    91: "5ae88d7a335a6e6175928af7f0d6a768102a168eeb167639c86f44f621e87b05",
    137: "db60fcb41f30983277a42832ac4ca56a3866981a3c03969a8fc06bc4cea72240",
}
