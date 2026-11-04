"""Human timestamp rendering. Persistence and machine protocols keep UTC offsets."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def display_timezone(name: str):
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return timezone(timedelta(hours=8)) if name == "Asia/Shanghai" else timezone.utc


def display_timestamp(value: str | None, timezone_name: str) -> str:
    """Render stored offset-aware timestamps in the platform's display timezone."""
    if not value:
        return ""
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if timestamp.tzinfo is None:
        return timestamp.strftime("%Y-%m-%d %H:%M:%S")  # Old naive values cannot be converted.
    display_tz = display_timezone(timezone_name)
    return timestamp.astimezone(display_tz).strftime("%Y-%m-%d %H:%M:%S")


def display_record(value, timezone_name: str):
    """Convert timestamp fields in human output without mutating stored records."""
    if isinstance(value, list):
        return [display_record(item, timezone_name) for item in value]
    if isinstance(value, dict):
        return {
            key: (display_timestamp(item, timezone_name)
                  if isinstance(item, str) and (key.endswith('_at') or key in {'at', 'timestamp'})
                  else display_record(item, timezone_name))
            for key, item in value.items()
        }
    return value


