.PHONY: setup download-data preprocess features train predict evaluate all clean

setup:
	pip install -r requirements.txt

download-data:
	python scripts/download_data.py

preprocess: download-data
	python scripts/preprocess.py

features: preprocess
	python scripts/features.py

train: features
	python scripts/train.py

predict: train
	python scripts/predict.py

evaluate: predict
	python scripts/evaluate.py

all: setup download-data preprocess features train predict evaluate

clean:
	rm -rf data/raw data/processed features models results