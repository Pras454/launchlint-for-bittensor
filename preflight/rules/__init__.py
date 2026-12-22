"""Rule registry: category name -> checker function."""
from . import config, incentive, security, structure

RULES = {
    "structure": structure.check,
    "security": security.check,
    "incentive": incentive.check,
    "config": config.check,
}
