# Experimental React + TypeScript + FastAPI Autonomous Perception App

Isolated experimental proof of concept on branch `feat/experimental-react-fastapi`.
Preserves the existing Streamlit deployment completely.

## Local Startup (Windows PowerShell & Linux)

```bash
# 1. Build React + TypeScript frontend
cd frontend
npm install
npm run build
cd ..

# 2. Run FastAPI backend (serves both /api/v1/* and the built React SPA on /)
pip install fastapi uvicorn python-multipart
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 3. Run backend tests
pytest -v backend/tests/
```

## Docker Build
```bash
docker build -f docker/Dockerfile.experimental -t autonomous-experimental .
docker run -p 8000:8000 autonomous-experimental
```
