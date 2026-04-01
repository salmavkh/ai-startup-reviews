from typing import List, Optional, Tuple

def country_sequence(prefer_country: Optional[str], extras: Optional[List[str]]) -> List[str]:
    """
    Build a storefront list: prefer_country first (if given), then extras.
    Dedup while preserving order.
    """
    seq = []
    if prefer_country:
        seq.append(prefer_country.lower())
    if extras:
        seq.extend([c.lower() for c in extras])
    seen, out = set(), []
    for c in seq:
        if c and c not in seen:
            out.append(c)
            seen.add(c)
    return out

def split_quota(total: int) -> Tuple[int, int]:
    """
    Split total roughly half/half; first gets +1 if odd.
    """
    return total // 2 + (total % 2), total // 2
