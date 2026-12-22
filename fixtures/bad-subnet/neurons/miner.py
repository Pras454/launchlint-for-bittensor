"""Example broken miner (fixture). Every flaw is intentional and fake."""
import subprocess

import torch

# preflight-fixture: SEC001 (fake value, not a real key)
mnemonic = "fixture words only this is not a real seed phrase at all ever"
# preflight-fixture: SEC003 (fake value)
api_key = "fixture-fake-key-0000000000"
# preflight-fixture: CFG001 / CFG002
netuid = 42
port = 8091
endpoint = "http://example.invalid/api"


def run(payload):
    # preflight-fixture: SEC010 (untrusted checkpoint, pickle load)
    model = torch.load("checkpoint.pt")
    result = eval(payload)
    subprocess.run("echo " + str(result), shell=True)
    return result


# preflight-fixture: SEC008 (axon served with no blacklist/allowlist)
def serve(axon):
    axon.attach(forward_fn=run).serve(netuid=netuid)
