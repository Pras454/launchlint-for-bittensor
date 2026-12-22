"""Example miner entrypoint (fixture)."""
import argparse
import logging
import os

logger = logging.getLogger(__name__)


def blacklist(synapse):
    """Only registered validators may query this miner (fixture)."""
    return False, "registered validators only"


def forward(synapse):
    return synapse


def serve_axon(axon, netuid):
    axon.attach(forward_fn=forward, blacklist_fn=blacklist).serve(netuid=netuid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--netuid", type=int, default=int(os.environ.get("NETUID", "1")))
    parser.add_argument("--axon.port", type=int, default=int(os.environ.get("AXON_PORT", "8091")))
    args = parser.parse_args()
    logger.info("miner starting on netuid %s", args.netuid)


if __name__ == "__main__":
    main()
