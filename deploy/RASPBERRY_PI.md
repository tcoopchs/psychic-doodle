# Deploying `psychic-doodle` on a Raspberry Pi 4 Model B

A Raspberry Pi 4 Model B (2 GB+ RAM) easily handles **30+ concurrent classroom students** when calling an external coach API (e.g. xAI `grok-4.20-0309-non-reasoning` or OpenRouter `google/gemini-2.5-flash`). The app is stateless, uses zero database writes, and holds the entire lesson catalog in ~2–5 MB of RAM.

*(Do not run a local LLM via Ollama/llama.cpp on the Pi 4 itself—use the Pi as the web/coach server calling an external API over HTTPS.)*

## 1. Recommended Hardware & OS
- **OS:** **Raspberry Pi OS Lite (64-bit / `arm64`, Bookworm)** — headless, ~100 MB idle RAM, and installs prebuilt Python wheels cleanly. *(Ubuntu Server 24.04 LTS 64-bit ARM also works.)*
- **Network:** Wired Ethernet with a static LAN IP or DHCP reservation from school IT so student bookmarks/QR codes never change.
- **Power & Storage:** Official 5V/3A USB-C power supply and a high-endurance microSD card (or small USB-3 SSD).

## 2. Install System Packages & Clone the Repo

```bash
sudo apt update && sudo apt install -y git python3-venv nginx
sudo useradd --system --no-create-home --shell /usr/sbin/nologin psychic-doodle
sudo mkdir -p /opt/psychic-doodle
sudo chown "$USER":"$USER" /opt/psychic-doodle

git clone https://github.com/tcoopchs/psychic-doodle.git /opt/psychic-doodle
cd /opt/psychic-doodle
python3 -m venv .venv
.venv/bin/pip install -r requirements-server.txt
```

## 3. Configure `.env`

```bash
cp /opt/psychic-doodle/.env.example /opt/psychic-doodle/.env
# Generate a strong 64-char SESSION_SECRET:
python3 -c "import secrets; print(secrets.token_hex(32))"
nano /opt/psychic-doodle/.env
```

Recommended production settings in `/opt/psychic-doodle/.env`:
```env
GRADER_BACKEND=xai
XAI_API_KEY=your-key-here
XAI_MODEL=grok-4.20-0309-non-reasoning

APP_ENV=production
SESSION_SECRET=<paste-generated-64-char-hex>
TEACHER_PIN=<your-teacher-pin>
SHOW_INSPECTOR=0
COOKIE_SECURE=auto
```

Lock down `.env` permissions and hand ownership to the service user:
```bash
sudo chown -R psychic-doodle:psychic-doodle /opt/psychic-doodle
sudo chmod 600 /opt/psychic-doodle/.env
```

## 4. Install `systemd` Service (with `--workers 1` for Pi)

Using **1 Uvicorn worker** (40 thread-pool slots + 64 pooled `httpx` connections) easily handles 30 concurrent students, halves RAM usage (~150–200 MB), and keeps `/teacher` live backend switching and IP rate limits consistent across every request:

```bash
sudo cp /opt/psychic-doodle/deploy/systemd/psychic-doodle.service /etc/systemd/system/
sudo mkdir -p /etc/systemd/system/psychic-doodle.service.d
sudo tee /etc/systemd/system/psychic-doodle.service.d/pi.conf >/dev/null <<'EOF'
[Service]
ExecStart=
ExecStart=/opt/psychic-doodle/.venv/bin/gunicorn web.app:app \
    -k uvicorn.workers.UvicornWorker \
    --workers 1 \
    --bind 127.0.0.1:8000 \
    --timeout 60 \
    --graceful-timeout 15 \
    --access-logfile - \
    --error-logfile -
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now psychic-doodle
sudo systemctl status psychic-doodle --no-pager
```

## 5. Enable Nginx Reverse Proxy (Plain HTTP Behind School Firewall)

```bash
sudo cp /opt/psychic-doodle/deploy/nginx/psychic-doodle.conf /etc/nginx/sites-available/psychic-doodle
sudo ln -sf /etc/nginx/sites-available/psychic-doodle /etc/nginx/sites-enabled/psychic-doodle
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl restart nginx
```

Verify locally on the Pi:
```bash
curl -s http://127.0.0.1/healthz
```
Students connect to `http://<pi-lan-ip>/` and teachers to `http://<pi-lan-ip>/teacher`.

## 6. Reduce SD Card Wear (Optional)

Cap `systemd-journald` disk usage so logs never wear out or fill the SD card:
```bash
sudo mkdir -p /etc/systemd/journald.conf.d
sudo tee /etc/systemd/journald.conf.d/sd-friendly.conf >/dev/null <<'EOF'
[Journal]
SystemMaxUse=50M
EOF
sudo systemctl restart systemd-journald
```

## 7. Updating Later (e.g., Wave 2 Lessons)

```bash
sudo -u psychic-doodle git -C /opt/psychic-doodle pull
sudo systemctl restart psychic-doodle
```
*(Browsers automatically revalidate `student.js` and `styles.css` via `Cache-Control: no-cache`, so student Chromebooks pick up UI updates without manual cache clearing.)*
