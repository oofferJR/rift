"""Which Aave V3 deployments can we actually measure, and on what endpoints?

Aave V3 emits the identical LiquidationCall signature on every chain it is
deployed to, so `fetch_liquidations` already works anywhere -- what it needs is
a pool address and an RPC that will serve a usable eth_getLogs range. Both have
to be verified rather than assumed: the V3 Pool proxy shares one address across
most L2s but not all, and the free endpoints differ wildly in what range they
allow (CONTRACT 30's lesson).

Probed per chain: current height, whether the pool address emits the topic at
all, and the largest getLogs window the endpoint will serve.
"""
import warnings; warnings.filterwarnings("ignore")
import httpx, json

TOPIC = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
L2_POOL = "0x794a61358D6845594F94dc1DB02A252b5b4814aD"
CHAINS = {
    "ethereum":  ("https://rpc.mevblocker.io", "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"),
    "arbitrum":  ("https://arb1.arbitrum.io/rpc", L2_POOL),
    "optimism":  ("https://mainnet.optimism.io", L2_POOL),
    "polygon":   ("https://polygon-rpc.com", L2_POOL),
    "base":      ("https://mainnet.base.org", "0xA238Dd80C259a72e81d7e4664a9801593F98d1c5"),
    "avalanche": ("https://api.avax.network/ext/bc/C/rpc", L2_POOL),
}


def rpc(url, method, params, timeout=45):
    r = httpx.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method,
                              "params": params}, timeout=timeout,
                   follow_redirects=True)
    j = r.json()
    if "error" in j:
        raise RuntimeError(str(j["error"])[:140])
    return j["result"]


print(f"{'chain':11} {'height':>12}  {'span ok':>8}  events  note")
print("-" * 92)
for name, (url, pool) in CHAINS.items():
    try:
        tip = int(rpc(url, "eth_blockNumber", []), 16)
    except Exception as e:
        print(f"{name:11} {'-':>12}  {'-':>8}  -       height failed: {str(e)[:40]}")
        continue
    best, got, note = 0, None, ""
    for span in (50_000, 10_000, 2_000, 500):
        lo, hi = tip - span, tip - 1
        try:
            res = rpc(url, "eth_getLogs", [{"fromBlock": hex(lo), "toBlock": hex(hi),
                                            "address": pool, "topics": [TOPIC]}])
            best, got = span, len(res or [])
            break
        except Exception as e:
            note = str(e)[:58]
    print(f"{name:11} {tip:>12,}  {best:>8,}  {got if got is not None else '-':<7} {note}")
