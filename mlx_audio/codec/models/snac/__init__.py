from functools import cache

from .snac import SNAC


@cache
def get_snac_24khz() -> SNAC:
    return SNAC.from_pretrained("mlx-community/snac_24khz").eval()
