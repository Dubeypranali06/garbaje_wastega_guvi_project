
.PHONY: eda train eval app clean

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

eda:
	python src/eda.py

train:
	python src/train.py --model efficientnetb0

eval:
	python src/evaluate.py

app:
	streamlit run app/streamlit_app.py

clean:
	rm -rf artifacts/*
