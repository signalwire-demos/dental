web: MOCK_MODE=${MOCK_MODE:-true} gunicorn agent:app --bind 0.0.0.0:$PORT --workers 1 --worker-class uvicorn.workers.UvicornWorker
