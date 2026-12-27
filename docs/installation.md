# Installation guide (Windows, Linux, macOS)

1. Install Python 3.10–3.12 (64-bit) and make sure `python --version` works.
2. Unzip the project and open a terminal inside `eyes-of-the-devil/`.
3. Create and activate a virtual environment (see README §7).
4. `pip install -r requirements.txt` (internet needed **only now**).
   * NVIDIA GPU: install the CUDA build of PyTorch first (official PyTorch install selector), then step 4.
5. Put your weights at `models/best.pt` (optional for first launch).
6. Start: `streamlit run app.py --server.address 127.0.0.1` (or `run_app.bat` / `./run_app.sh`). Open the address shown (normally http://localhost:8501).
7. Run tests: `python -m pytest tests -q`.

## Version note
`requirements.txt` uses minimum versions, not pins. The author tool built this project in a sandbox **without internet**, so it could
not install or cross-check the newest Streamlit/PyTorch/Ultralytics releases against each other. If `pip` reports a conflict, create a
fresh virtual environment, install PyTorch first, then the rest; if a newer Streamlit changes an API, tell your guide/author the exact
error message from the terminal.

## Proving offline operation
1. `python scripts/offline_check.py` → all checks PASS.
2. Turn Wi-Fi off / unplug the network, start the app, load the model, process a video. It must work.
3. In Settings keep **Offline mode** and **Network guard** ticked; any attempted outside connection raises an error instead of silently going out.
