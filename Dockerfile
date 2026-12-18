FROM python:3.12-slim AS cpu
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --no-cache-dir -r requirements.txt \
 && python -m pip check
COPY . .
CMD ["python", "verify_ssvep.py", "--tables-only"]
