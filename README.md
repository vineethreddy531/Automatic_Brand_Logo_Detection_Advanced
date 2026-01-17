
# Automatic Brand Logo Detection (Advanced)

## Run
pip install -r requirements.txt
python -m scripts.train

## Webcam
python src/inference_engine/webcam.py

## API
uvicorn src.api.main:app --reload
