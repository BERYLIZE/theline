#!/usr/bin/env bash
# Run ON THE GPU BOX. Clones MuseTalk 1.5, fetches weights from HF (uses your
# Pro token for fast downloads), and prepares the default avatar.
set -euo pipefail

THIRD_PARTY="$(dirname "$0")/../third_party"
mkdir -p "$THIRD_PARTY"
cd "$THIRD_PARTY"

if [ ! -d MuseTalk ]; then
  git clone https://github.com/TMElyralab/MuseTalk.git
fi
cd MuseTalk

pip install -r requirements.txt
pip install --no-cache-dir huggingface_hub

# Weights (MIT / commercial-clean). HF_TOKEN env var enables Pro bandwidth.
python -m huggingface_hub.commands.huggingface_cli download TMElyralab/MuseTalk \
  --local-dir models/musetalk
python -m huggingface_hub.commands.huggingface_cli download stabilityai/sd-vae-ft-mse \
  --local-dir models/sd-vae-ft-mse
python -m huggingface_hub.commands.huggingface_cli download yzd-v/DWPose \
  --local-dir models/dwpose

echo ""
echo "Now prepare your avatar from a short front-facing video:"
echo "  python -m scripts.realtime_inference --avatar_id avatar1 \\"
echo "      --preparation --video_path /path/to/your_face.mp4"
echo "Then set AVATAR_BACKEND=musetalk in .env and start the server."
