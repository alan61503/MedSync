MedSync backend

Run (development), from the repository root:

pip install -r requirements.txt
# Note: installing `torch` may require platform-specific wheels, see https://pytorch.org
python backend/simple_flask_server.py          # API used by the frontend (port 8000); loads the model in the background

Environment:
- `GROQ_API_KEY` (environment or root `.env`) and `GROQ_MODEL` (environment only) for AI verification.
- `MEDSYNC_MODEL` to choose the deployed model in `backend/models/` (default: resnet50_real_normal_vs_osteoporosis).
