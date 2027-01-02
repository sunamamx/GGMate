"""Helper CLI for WeChatPadPro auth key generation, QR login, and status check.

Usage examples (on zzh or via SSH tunnel):
    python scripts/wechat_padpro_login.py gen-key --admin-key <ADMIN_KEY> --days 365
    python scripts/wechat_padpro_login.py qr --auth-key <AUTH_KEY> --out /tmp/wx_login_qr.png
    python scripts/wechat_padpro_login.py status --auth-key <AUTH_KEY>
    python scripts/wechat_padpro_login.py profile --auth-key <AUTH_KEY>
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx

_DATA_URI_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)


def _pretty(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def _find_b64_image(obj: Any) -> str:
    if isinstance(obj, dict):
        for key in ("QrCodeUrl", "QrCodeBase64", "qrCode", "QrCode", "Image", "img"):
            val = obj.get(key)
            if (
                isinstance(val, str)
                and (val.startswith("data:image") or len(val) > 200)
                and not val.startswith("http")
            ):
                return _DATA_URI_RE.sub("", val.strip())
        for val in obj.values():
            found = _find_b64_image(val)
            if found:
                return found
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="WeChatPadPro login helper for GGMate")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:1239",
        help="WeChatPadPro HTTP API base URL (default: http://127.0.0.1:1239)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("gen-key", help="Generate a new AuthKey via /admin/GenAuthKey1")
    p_gen.add_argument("--admin-key", required=True, help="ADMIN_KEY from deploy/wechat-padpro/.env")
    p_gen.add_argument("--days", type=int, default=365)
    p_gen.add_argument("--count", type=int, default=1)
    p_gen.add_argument("--remark", default="ggmate")

    p_qr = sub.add_parser("qr", help="Fetch QR code via /login/GetLoginQrCodeNew")
    p_qr.add_argument("--auth-key", required=True)
    p_qr.add_argument("--out", default="", help="Optional path to save base64 QR PNG")

    p_status = sub.add_parser("status", help="Check login status via /login/GetLoginStatus")
    p_status.add_argument("--auth-key", required=True)

    p_profile = sub.add_parser("profile", help="Fetch logged-in profile via /user/GetProfile")
    p_profile.add_argument("--auth-key", required=True)

    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    with httpx.Client(timeout=20.0, trust_env=False) as client:
        if args.cmd == "gen-key":
            resp = client.post(
                f"{base}/admin/GenAuthKey1",
                params={"key": args.admin_key},
                json={"Count": args.count, "Days": args.days, "Remark": args.remark},
            )
            resp.raise_for_status()
            print(_pretty(resp.json()))
            return 0

        if args.cmd == "qr":
            resp = client.post(
                f"{base}/login/GetLoginQrCodeNew",
                params={"key": args.auth_key},
                json={"Check": False, "Proxy": ""},
            )
            resp.raise_for_status()
            data = resp.json()
            if args.out:
                b64 = _find_b64_image(data)
                if b64:
                    out_path = Path(args.out)
                    out_path.write_bytes(base64.b64decode(b64))
                    print(f"Saved QR image to {out_path}")
                else:
                    print("No base64 QR image found in response; check QrCodeUrl in JSON below.")
            print(_pretty(data))
            return 0

        if args.cmd == "status":
            resp = client.get(f"{base}/login/GetLoginStatus", params={"key": args.auth_key})
            resp.raise_for_status()
            print(_pretty(resp.json()))
            return 0

        if args.cmd == "profile":
            resp = client.get(f"{base}/user/GetProfile", params={"key": args.auth_key})
            resp.raise_for_status()
            print(_pretty(resp.json()))
            return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
