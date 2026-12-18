# run in terminal: VPN OFF
# pip download -r requirements.txt -d ./wheels
# pip download --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.12 --implementation cp --abi cp312 -r requirements.txt -d ./wheels-linux


FROM python:3.12-slim

WORKDIR /app

COPY wheels-linux/ /app/wheels-linux/
COPY requirements.txt .

RUN pip install --no-index --find-links=/app/wheels-linux -r requirements.txt \
    && rm -rf /app/wheels-linux

COPY src/ /app/src/
COPY models/ /app/models/
COPY config/ /app/config/

EXPOSE 8000

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]


