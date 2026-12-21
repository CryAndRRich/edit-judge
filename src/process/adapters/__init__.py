from .crawled import crawled_sources
from .gier import gier
from .mineo import mineo

ADAPTERS = {"crawled": crawled_sources, "gier": gier, "mineo": mineo}
