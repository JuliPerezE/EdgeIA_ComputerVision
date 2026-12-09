IMAGE_NAME = edgeia-vision

.PHONY: build run sim

build:
	docker build -t $(IMAGE_NAME) .

run:
	docker run --rm -p 8501:8501 --add-host=host.docker.internal:host-gateway --name $(IMAGE_NAME) $(IMAGE_NAME)

sim:
	python kuka_simulador.py