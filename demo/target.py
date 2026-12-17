"""Demo target: naive hot functions inside the editable section.

Run:  replicate demo        (or: python -m replicate.cli run demo/target.py)
The brain should pick a Copperhead transform, the sandbox verifies
semantics, the tournament measures it, and the change is applied with
a backup + ledger entry. Rollback: replicate rollback demo/target.py
"""

# === Start Editable Section ===
def checksum(n):
    total = 0.0
    for i in range(n):
        total += (i % 97) * 1.5 - (i % 13)
    return total


def count_hits(xs, limit):
    hits = 0
    for x in xs:
        if x > limit:
            hits += 1
    return hits
# === End Editable Section ===

__replicate_cases__ = {
    "checksum": [(1000,), (400000,)],
    "count_hits": [([1, 5, 9, 2, 7] * 2000, 4), (list(range(10000)), 5000)],
}
__replicate_tests__ = [
    "assert checksum(0) == 0.0",
    "assert count_hits([1, 9, 2], 4) == 1",
]

if __name__ == "__main__":
    print(checksum(50000), count_hits(list(range(5000)), 2500))
