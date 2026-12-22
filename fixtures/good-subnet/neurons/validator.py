"""Example validator entrypoint (fixture).

Shows the patterns LaunchLint for Bittensor looks for: measured scores,
finite- and non-negative-guarded normalized weights written with set_weights and its result checked,
a metagraph sync
before scoring, only serving non-validator axons queried, query timeouts,
response status checked before scoring,
try/except around the loop, and per-UID logging.
"""
import argparse
import logging
import math
import os
import time

logger = logging.getLogger(__name__)
QUERY_TIMEOUT = 12
EPOCH_INTERVAL = 60


def normalize(scores):
    scores = [max(0.0, score) if math.isfinite(score) else 0.0
              for score in scores]
    total = sum(scores)
    if total <= 0:
        # All-zero epoch: explicit uniform fallback, never send
        # an all-zero vector silently.
        logger.warning("all scores zero; uniform fallback weights")
        return [1.0 / len(scores) for _ in scores] if scores else []
    return [score / total for score in scores]


def run_epoch(dendrite, subtensor, metagraph, uids):
    metagraph.sync(subtensor=subtensor)
    if not all(0 <= uid < metagraph.n for uid in uids):
        logger.error("UID out of range; skipping epoch")
        return
    serving_uids = [uid for uid in uids
                    if metagraph.axons[uid].is_serving
                    and not metagraph.validator_permit[uid]]
    responses = dendrite.query(uids=serving_uids, timeout=QUERY_TIMEOUT)
    scores = [
        float(getattr(r, "score", 0.0))
        if getattr(r.dendrite, "status_code", 0) == 200 else 0.0
        for r in responses
    ]
    weights = normalize(scores)
    if len(set(serving_uids)) != len(serving_uids):
        logger.error("duplicate UIDs; skipping epoch")
        return
    if len(serving_uids) != len(weights):
        logger.error("uid/weight length mismatch; skipping epoch")
        return
    for uid, weight in zip(serving_uids, weights):
        logger.info("uid %s weight %.6f", uid, weight)
    success = subtensor.set_weights(uids=serving_uids, weights=weights)
    if not success:
        logger.error("set_weights failed; previous weights stay in force")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--netuid", type=int, default=int(os.environ.get("NETUID", "1")))
    args = parser.parse_args()
    logger.info("validator starting on netuid %s", args.netuid)
    while True:
        try:
            run_epoch(dendrite=None, subtensor=None, metagraph=None, uids=[])
        except Exception:
            logger.exception("epoch failed; backing off")
        time.sleep(EPOCH_INTERVAL)


if __name__ == "__main__":
    main()
