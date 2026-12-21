import secrets

from ..common.env import ENV
from ..paths import RAW_DIR


def user_agent() -> str:
    contact = ENV.get("CRAWLER_CONTACT", "").strip()
    suffix = f"; contact: {contact}" if contact else ""
    return f"EditJudge-crawler/0.1 (non-commercial student project{suffix})"


def username_salt() -> str:
    if ENV.get("CRAWLER_SALT"):
        return ENV["CRAWLER_SALT"]
    salt_file = RAW_DIR / ".salt"
    if not salt_file.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        salt_file.write_text(secrets.token_hex(16), encoding="utf-8")
    return salt_file.read_text(encoding="utf-8").strip()
