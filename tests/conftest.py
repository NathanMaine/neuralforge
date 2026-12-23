import os

# Starlette's TestClient sends "Host: testserver".
os.environ.setdefault("NEURALFORGE_ALLOWED_HOSTS", "localhost,127.0.0.1,::1,testserver")
