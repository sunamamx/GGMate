# Platform Adapters & Active Push API Guide

GGMate normalizes all messaging platforms into unified `MessageEvent` and `OutboundMessage` contracts via `BaseAdapter`. Multiple adapters can run simultaneously on the same FastAPI server.

---

## 1. Mock CLI (`mock_cli`)

Enabled by default for zero-setup local testing.

```yaml
adapters:
  mock_cli:
    enabled: true
```

Run interactively:

```bash
ggmate-mock
```

---

## 2. OneBot v11 (`onebot_v11`)

Compatible with **NapCat**, **LLOneBot**, **Lagrange.OneBot**, and any standard OneBot v11 implementation. Supports both **Reverse WebSocket** and **HTTP Webhook**.

### Configuration (`config.yaml` & `.env`)

```yaml
adapters:
  onebot_v11:
    enabled: true
    ws_path: "/ws/onebot"
    webhook_path: "/webhook/onebot"
    api_base_url: "http://127.0.0.1:5700"
```

```env
ONEBOT_ACCESS_TOKEN=your-shared-secret
```

### Client Setup

- **Reverse WS URL**: `ws://<ggmate-host>:8000/ws/onebot` (pass `Authorization: Bearer <ONEBOT_ACCESS_TOKEN>`).
- **HTTP Webhook URL**: `http://<ggmate-host>:8000/webhook/onebot`.
- Outbound messages are sent over the active Reverse WS connection or via HTTP POST to `api_base_url` (`/send_private_msg`, `/send_group_msg`).

---

## 3. Official QQ Bot API (`qq_official`)

Supports both **Ed25519 Webhook** (recommended for production) and **WebSocket Gateway** modes.

### Configuration (`config.yaml` & `.env`)

```yaml
adapters:
  qq_official:
    enabled: true
    mode: "webhook"   # "webhook" or "ws"
    webhook_path: "/webhook/qq"
    sandbox: false
```

```env
QQ_APP_ID=your-qq-bot-app-id
QQ_CLIENT_SECRET=your-qq-bot-client-secret
```

### Webhook Verification (Ed25519)

1. Expose `https://<your-domain>/webhook/qq` over HTTPS.
2. Configure the callback URL in the QQ Open Platform console.
3. GGMate automatically verifies `X-Signature-Ed25519` / `X-Signature-Timestamp` headers and responds to `op: 13` validation challenges using `client_secret`.
4. Access tokens are fetched and cached automatically via `https://bots.qq.com/app/getAppAccessToken`.

---

## 4. WeChat KeAiMao (`wechat_keaimao`)

Integrates with KeAiMao / compatible WeChat HTTP callback bridges.

### Configuration (`config.yaml` & `.env`)

```yaml
adapters:
  wechat_keaimao:
    enabled: true
    webhook_path: "/webhook/wechat"
    api_base_url: "http://127.0.0.1:8090"
```

```env
WECHAT_API_TOKEN=your-wechat-bridge-token
```

Point the KeAiMao event callback to `http://<ggmate-host>:8000/webhook/wechat`.

---

## 5. Personal WeChat via WeChatPadPro (Linux Docker iPad Protocol)

GGMate includes a self-hosted `wechat_padpro` adapter supporting both **private chats** and **WeChat group chats** over WebSocket (`/ws/GetSyncMsg`) and HTTP API (`/message/SendTextMessage`, `/message/SendImageNewMessage`).

### 1) Deploy Isolated WeChatPadPro Stack

```bash
cd deploy/wechat-padpro
cp .env.example .env   # replace CHANGE_ME secrets
docker compose up -d
```

### 2) Generate AuthKey & Scan QR Code (Use a Secondary Account)

```bash
python scripts/wechat_padpro_login.py gen-key --admin-key <ADMIN_KEY> --days 365
python scripts/wechat_padpro_login.py qr --auth-key <AUTH_KEY> --out /tmp/wx_qr.png
python scripts/wechat_padpro_login.py status --auth-key <AUTH_KEY>
```

### 3) Enable in `config.yaml` & `.env`

```yaml
adapters:
  wechat_padpro:
    enabled: true
    mode: "ws"
    api_base_url: "http://127.0.0.1:1239"
```

```env
WECHAT_PADPRO_AUTH_KEY=your-generated-auth-key
```

---

## 6. WeCom (Enterprise WeChat / 企业微信自建应用)

Official, zero-ban-risk WeChat integration via a WeCom self-built app. With WeCom's built-in **微信插件 (WeChat Plugin)** enabled, users can chat with GGMate directly inside personal WeChat (text + images).

### Configuration (`config.yaml` & `.env`)

```yaml
adapters:
  wecom:
    enabled: true
    webhook_path: "/webhook/wecom"
    api_base_url: "https://qyapi.weixin.qq.com" # or fixed egress proxy e.g. https://120.55.170.53:18443
    # proxy_ca_cert: "/opt/dialogue-gateway/certs/wecom-proxy-aliyun.crt"
    max_message_age_seconds: 120
    max_text_chunk_bytes: 1900
    download_inbound_images: true
```

```env
WECOM_CORP_ID=wwxxxxxxxxxxxxxxxx
WECOM_AGENT_ID=1000002
WECOM_SECRET=your-app-secret
WECOM_TOKEN=your-callback-token
WECOM_ENCODING_AES_KEY=your-43-char-aes-key
WECOM_API_BASE_URL=https://120.55.170.53:18443
WECOM_PROXY_TOKEN=your-egress-proxy-token
WECOM_PROXY_CA_CERT=/opt/dialogue-gateway/certs/wecom-proxy-aliyun.crt
```

Point the WeCom app callback URL (接收消息 API) to your public HTTPS endpoint (e.g. `https://dkh.net.cn/ggmate/webhook/wecom` proxied to `http://127.0.0.1:8020/webhook/wecom`).

---

## 7. Active Push REST API (`POST /api/v1/send`)

Send proactive notifications from external scripts, CI pipelines, or monitoring alerts through any registered adapter.

### Configuration

```yaml
push_api:
  enabled: true
```

```env
PUSH_API_TOKEN=change-me-push-token
```

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/api/v1/send \
  -H "Authorization: Bearer change-me-push-token" \
  -H "Content-Type: application/json" \
  -d '{
    "platform": "onebot_v11",
    "chat_type": "group",
    "channel_id": "123456789",
    "text": "Deployment succeeded!"
  }'
```

### Response

```json
{
  "ok": true,
  "platform": "onebot_v11",
  "result": { "...": "..." }
}
```

### Status Codes

- `200 OK` — Message dispatched via adapter.
- `401 Unauthorized` — Missing `Authorization: Bearer <token>` header.
- `403 Forbidden` — Invalid token or `PUSH_API_TOKEN` not configured.
- `404 Not Found` — Requested platform adapter is not registered/enabled.
- `422 Unprocessable Content` — Neither `text` nor `segments` provided.
