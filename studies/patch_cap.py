import sys
p = "data/aave.py"
s = open(p).read()

old = '''                        m = re.search(r"up to (?:a )?([\\d,_]+) block", low)
                        cap = int(m.group(1).replace(",", "").replace("_", "")) if m else None
'''
new = '''                        cap = _stated_block_cap(low)
'''
assert old in s, "call-site anchor not found"
s = s.replace(old, new, 1)

helper = '''def _stated_block_cap(msg: str) -> int | None:
    """The block-range cap an endpoint states in a range complaint, if any.

    Every provider phrases this differently and there is no standard field for
    it, so the only thing they share is a number next to the word "block".
    All three of these came back from endpoints in this module's own rotation,
    at the same query, on the same day:

        "You can make eth_getLogs requests with up to a 10 block range"
        "ranges over 100 blocks are not supported on free plan"
        "Block range too large: maximum allowed is 50 blocks on your plan"

    Only the first was recognised before, so the other two endpoints were never
    identified as useless and stayed in the rotation complaining. Three
    endpoints complaining is indistinguishable from a real range limit, so
    `fetch_liquidations` halved its page in response -- repeatedly, chasing a
    50-block cap with a floor of 100 it could never reach -- and a pull that
    the one good endpoint serves at 10,000 blocks a page ground along at 625.

    The smallest stated number wins: a message naming several is describing the
    tightest limit it will actually enforce.
    """
    nums = [int(n.replace(",", "").replace("_", ""))
            for n in re.findall(r"([0-9][0-9,_]*)\\s*blocks?\\b", msg)]
    nums += [int(n.replace(",", "").replace("_", ""))
             for n in re.findall(r"blocks?\\b[^0-9]{0,24}?([0-9][0-9,_]*)", msg)]
    return min(nums) if nums else None


'''
anchor = "class Rpc:\n"
assert anchor in s, "class anchor not found"
s = s.replace(anchor, helper + anchor, 1)
open(p, "w").write(s)
print("patched")
