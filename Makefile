.PHONY: build run clean

IMAGE_NAME := practica_4

build:
	docker build -t $(IMAGE_NAME) .

run:
	docker run -it \
	    --shm-size=8g \
	    -u 0 \
	    -e HOME=/root \
	    -e MPLCONFIGDIR=/tmp \
	    -e NUMBA_CACHE_DIR=/tmp/numba_cache \
	    -e FONTCONFIG_PATH=/tmp \
	    -v "$(shell pwd)":/app \
	    --rm \
	    $(IMAGE_NAME)

clean:
	rm -rf pretrained_models/ tts_cache/ results/
	docker rmi $(IMAGE_NAME) 2>/dev/null || true
