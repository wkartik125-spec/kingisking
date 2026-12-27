#!/usr/bin/env bash
# Linux / macOS launcher. Activate your virtual environment first.
cd "$(dirname "$0")"
streamlit run app.py --server.address 127.0.0.1
