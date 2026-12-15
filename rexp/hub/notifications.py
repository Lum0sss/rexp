"""Multi-channel per-user notification dispatcher (stdlib only).

Supports domestic-friendly channels:
  - email (shared Hub SMTP + per-user recipient address)
  - serverchan (Server酱 Turbo SendKey)
  - pushplus (PushPlus WeChat token)
  - bark (iOS Bark server + device key)
  - qq_onebot (OneBot v11 HTTP API: NapCat / Lagrange / LLOneBot)
  - dingtalk (DingTalk robot webhook + optional HMAC-SHA256 secret)
  - feishu (Feishu/Lark robot webhook + optional HMAC-SHA256 secret)
  - wecom (WeCom/企业微信 robot webhook)
  - webhook (generic JSON POST webhook)
"""
from __future__ import annotations

import base64
from email.message import EmailMessage
import hashlib
import hmac
import json
import smtplib
import ssl
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

SUPPORTED_CHANNELS = (
    "email",
    "serverchan",
    "pushplus",
    "bark",
    "qq_onebot",
    "dingtalk",
    "feishu",
    "wecom",
    "webhook",
)


def _post_json(url: str, payload: dict, *, headers: dict | None = None, timeout: float = 10.0) -> dict:
    req_headers = {"Content-Type": "application/json; charset=utf-8", **(headers or {})}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw) if raw.strip() else {"status": resp.status}
            except ValueError:
                return {"status": resp.status, "text": raw[:200]}
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Network error: {exc}") from exc


def _send_email(cfg: dict, title: str, body: str, smtp_cfg: dict | None) -> dict:
    to_email = str(cfg.get("to_email") or "").strip()
    if not to_email or "@" not in to_email:
        raise ValueError("Please configure a valid recipient email address")
    if not smtp_cfg or not smtp_cfg.get("host") or not smtp_cfg.get("username") or not smtp_cfg.get("password"):
        raise ValueError("Hub SMTP server is not configured yet; ask an administrator to configure it")
    host = str(smtp_cfg["host"]).strip()
    port = int(smtp_cfg.get("port") or 465)
    use_ssl = bool(smtp_cfg.get("use_ssl", True))
    username = str(smtp_cfg["username"]).strip()
    password = str(smtp_cfg["password"])
    sender = str(smtp_cfg.get("from_email") or username).strip()

    msg = EmailMessage()
    msg["Subject"] = title
    msg["From"] = sender
    msg["To"] = to_email
    msg.set_content(body)

    if use_ssl:
        with smtplib.SMTP_SSL(host, port, timeout=12, context=ssl.create_default_context()) as client:
            client.login(username, password)
            client.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=12) as client:
            client.starttls(context=ssl.create_default_context())
            client.login(username, password)
            client.send_message(msg)
    return {"delivered_to": to_email}


def _send_serverchan(cfg: dict, title: str, body: str) -> dict:
    sendkey = str(cfg.get("sendkey") or "").strip()
    if not sendkey:
        raise ValueError("Server酱 SendKey is required")
    url = f"https://sctapi.ftqq.com/{quote(sendkey, safe='')}.send"
    res = _post_json(url, {"title": title[:32], "desp": body})
    if isinstance(res, dict) and res.get("code") not in (None, 0):
        raise RuntimeError(f"Server酱 error: {res.get('message') or res}")
    return res


def _send_pushplus(cfg: dict, title: str, body: str) -> dict:
    token = str(cfg.get("token") or "").strip()
    if not token:
        raise ValueError("PushPlus Token is required")
    res = _post_json(
        "https://www.pushplus.plus/send",
        {"token": token, "title": title, "content": body, "template": "txt"},
    )
    if isinstance(res, dict) and res.get("code") not in (None, 200):
        raise RuntimeError(f"PushPlus error: {res.get('msg') or res}")
    return res


def _send_bark(cfg: dict, title: str, body: str) -> dict:
    server = str(cfg.get("server_url") or "https://api.day.app").strip().rstrip("/")
    device_key = str(cfg.get("device_key") or "").strip()
    if not device_key:
        raise ValueError("Bark device key is required")
    if not server.startswith(("http://", "https://")):
        raise ValueError("Bark server_url must start with http:// or https://")
    res = _post_json(f"{server}/push", {"device_key": device_key, "title": title, "body": body, "group": "REXP"})
    if isinstance(res, dict) and res.get("code") not in (None, 200):
        raise RuntimeError(f"Bark error: {res.get('message') or res}")
    return res


def _send_qq_onebot(cfg: dict, title: str, body: str) -> dict:
    api_url = str(cfg.get("api_url") or "").strip().rstrip("/")
    target_type = str(cfg.get("target_type") or "private").strip()
    target_id = str(cfg.get("target_id") or "").strip()
    access_token = str(cfg.get("access_token") or "").strip()
    if not api_url.startswith(("http://", "https://")):
        raise ValueError("OneBot API URL must start with http:// or https://")
    if not target_id.isdigit():
        raise ValueError("QQ target_id (QQ number or group ID) must be numeric")
    headers = {"Authorization": f"Bearer {access_token}"} if access_token else {}
    message = f"{title}\n{body}"
    if target_type == "group":
        endpoint = f"{api_url}/send_group_msg"
        payload = {"group_id": int(target_id), "message": message}
    else:
        endpoint = f"{api_url}/send_private_msg"
        payload = {"user_id": int(target_id), "message": message}
    res = _post_json(endpoint, payload, headers=headers)
    if isinstance(res, dict) and res.get("status") == "failed":
        raise RuntimeError(f"OneBot error: {res.get('wording') or res.get('msg') or res}")
    return res


def _send_dingtalk(cfg: dict, title: str, body: str) -> dict:
    url = str(cfg.get("webhook_url") or "").strip()
    secret = str(cfg.get("secret") or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("DingTalk webhook_url must start with http:// or https://")
    if secret:
        ts = str(int(time.time() * 1000))
        sign_str = f"{ts}\n{secret}".encode("utf-8")
        sign = base64.b64encode(hmac.new(secret.encode("utf-8"), sign_str, digestmod=hashlib.sha256).digest()).decode("ascii")
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}{urlencode({'timestamp': ts, 'sign': sign})}"
    res = _post_json(url, {"msgtype": "text", "text": {"content": f"{title}\n{body}"}})
    if isinstance(res, dict) and res.get("errcode") not in (None, 0):
        raise RuntimeError(f"DingTalk error: {res.get('errmsg') or res}")
    return res


def _send_feishu(cfg: dict, title: str, body: str) -> dict:
    url = str(cfg.get("webhook_url") or "").strip()
    secret = str(cfg.get("secret") or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("Feishu webhook_url must start with http:// or https://")
    payload: dict = {"msg_type": "text", "content": {"text": f"{title}\n{body}"}}
    if secret:
        ts = str(int(time.time()))
        string_to_sign = f"{ts}\n{secret}".encode("utf-8")
        sign = base64.b64encode(hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()).decode("ascii")
        payload["timestamp"] = ts
        payload["sign"] = sign
    res = _post_json(url, payload)
    if isinstance(res, dict) and res.get("code") not in (None, 0) and res.get("StatusCode") not in (None, 0):
        raise RuntimeError(f"Feishu error: {res.get('msg') or res}")
    return res


def _send_wecom(cfg: dict, title: str, body: str) -> dict:
    url = str(cfg.get("webhook_url") or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("WeCom webhook_url must start with http:// or https://")
    res = _post_json(url, {"msgtype": "text", "text": {"content": f"{title}\n{body}"}})
    if isinstance(res, dict) and res.get("errcode") not in (None, 0):
        raise RuntimeError(f"WeCom error: {res.get('errmsg') or res}")
    return res


def _send_webhook(cfg: dict, title: str, body: str) -> dict:
    url = str(cfg.get("webhook_url") or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("Webhook URL must start with http:// or https://")
    return _post_json(url, {"source": "rexp-hub", "title": title, "body": body})


def send_channel(channel: str, cfg: dict, title: str, body: str, *, smtp_cfg: dict | None = None) -> dict:
    if channel not in SUPPORTED_CHANNELS:
        raise ValueError(f"Unsupported notification channel: {channel!r}")
    if channel == "email":
        return _send_email(cfg, title, body, smtp_cfg)
    if channel == "serverchan":
        return _send_serverchan(cfg, title, body)
    if channel == "pushplus":
        return _send_pushplus(cfg, title, body)
    if channel == "bark":
        return _send_bark(cfg, title, body)
    if channel == "qq_onebot":
        return _send_qq_onebot(cfg, title, body)
    if channel == "dingtalk":
        return _send_dingtalk(cfg, title, body)
    if channel == "feishu":
        return _send_feishu(cfg, title, body)
    if channel == "wecom":
        return _send_wecom(cfg, title, body)
    return _send_webhook(cfg, title, body)


def dispatch_user_notification(store, username: str, title: str, body: str) -> dict:
    """Deliver a notification to all enabled channels configured by `username`."""
    user_cfg = store.get_user_notifications(username)
    channels = user_cfg.get("channels") if isinstance(user_cfg.get("channels"), dict) else {}
    smtp_cfg = store.get_hub_setting("smtp")
    sent, errors = [], {}
    for name in SUPPORTED_CHANNELS:
        ch_cfg = channels.get(name)
        if not isinstance(ch_cfg, dict) or not ch_cfg.get("enabled"):
            continue
        try:
            send_channel(name, ch_cfg, title, body, smtp_cfg=smtp_cfg)
            sent.append(name)
        except Exception as exc:
            errors[name] = str(exc)
    return {"sent": sent, "errors": errors}
