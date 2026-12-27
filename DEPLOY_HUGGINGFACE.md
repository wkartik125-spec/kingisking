# Putting EYES OF THE DEVIL on Hugging Face Spaces

A Space gives you one public link anyone can open in a browser. It is free, it runs
Streamlit natively, and it is built for exactly this kind of model demo.

Everything below you do yourself, because it needs your Hugging Face account. Nobody
else should ever type your access token, and you should not paste it into a chat.

## Before you start: four things will be different online

1. **No GPU on the free tier.** Detection at 1280 px will be slow — expect seconds per
   frame, not 65 frames per second. Say so on the Space page so nobody thinks the model
   is slow. The 65 FPS figure in your report is your laptop's RTX 2050, and that stays
   true.
2. **The live camera will not work.** The webcam page reads a camera attached to the
   machine running the code — which is now a server in a data centre, not your laptop.
   Visitors can still upload a video and process it.
3. **The database starts empty.** Your 50,338 stored detections live in
   `data/eyes_of_the_devil.db` on this laptop, and that file is deliberately not
   committed. The dashboard online will show zeros until someone processes a video.
   Space storage is also wiped when the Space restarts.
4. **The offline guard must be off.** `core/offline_guard.py` blocks outbound network
   calls. That is the right behaviour on your laptop and the wrong behaviour on a
   hosted server. Turn it off in Settings on the Space, or set `offline_mode` to false.

## Steps

1. Create an account at huggingface.co, then **New → Space**.
2. Name it, choose **Streamlit** as the SDK, pick the free CPU hardware, and choose
   Public.
3. The Space is a git repository. Clone it, copy this project in, and push:

```
git clone https://huggingface.co/spaces/<your-username>/<your-space>
```

Copy into the clone: `app.py`, `pages/`, `core/`, `utils/`, `config/`, `database/`,
`training/`, `requirements.txt`, and `models/best.pt`.

Do **not** copy: `.venv/`, `data/`, `outputs/`, `update_backup/`, `tests/`.

4. The Space needs its own `README.md` with this at the very top, before anything else:

```
---
title: Eyes Of The Devil
emoji: 👁️
colorFrom: blue
colorTo: yellow
sdk: streamlit
sdk_version: 1.67.0
app_file: app.py
pinned: false
license: mit
---
```

5. `models/best.pt` is 5.25 MB, which is under Hugging Face's 10 MB limit, so plain git
   handles it and you do not need Git LFS.

6. Commit and push:

```
git add .
git commit -m "EYES OF THE DEVIL: aerial object detection dashboard"
git push
```

The Space builds itself and the link goes live in a few minutes.

## One thing to check before you make it public

The repository will carry the four author names, from `config/settings.py` and
`README.md`. It will not carry e-mail addresses or enrolment numbers. If you would
rather the names were not on a public page either, edit those two files first.

The three evaluation clips carry an **iStock watermark**. They are not committed, so
they will not be published — keep it that way unless you have a licence for them.
