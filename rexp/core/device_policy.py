"""Node-wide device access policy, pinned to driver-provided stable identities."""
from __future__ import annotations

import json
import re


def devices_from_node(node: dict) -> list[dict]:
    devices = node.get('gpu_devices') or []
    return json.loads(devices) if isinstance(devices, str) else devices


def device_uuid(device: dict) -> str | None:
    value = device.get('uuid')
    # Do not persist synthetic indices, board/chip indices or PCI addresses as UUIDs.
    if isinstance(value, str) and value.startswith(('GPU-', 'MIG-')):
        return value
    if device.get('backend') == 'musa' and isinstance(value, str) and re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', value):
        return value
    return None


def allocation_uuids(node: dict, indices: list[int]) -> list[str] | None:
    by_index = {d['index']: device_uuid(d) for d in devices_from_node(node)}
    values = [by_index.get(i) for i in indices]
    return values if all(values) else None


def device_matches_model(device: dict, model: str | None) -> bool:
    """Case-insensitive token-bounded match against a device's reported model name."""
    if not model:
        return True
    query = " ".join(str(model).lower().split())
    name = " ".join(str(device.get("name") or "").lower().split())
    if not query or not name:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(query)}(?![a-z0-9])", name))


def policy_snapshot(config, node: dict) -> dict:
    allowed = config.allowed_device_uuids
    devices = devices_from_node(node)
    present = {device_uuid(d) for d in devices if device_uuid(d)}
    return {
        'schema_version': 1,
        'mode': 'all' if allowed is None else 'selected',
        'allowed_device_uuids': allowed,
        'missing_device_uuids': sorted(set(allowed or []) - present),
        'devices': [{**d, 'stable_id': device_uuid(d),
                     'allowed': allowed is None or device_uuid(d) in allowed} for d in devices],
        'message': 'Changes apply to new allocations; running tasks keep their devices.',
    }
