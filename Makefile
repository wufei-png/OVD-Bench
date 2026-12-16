IMAGE ?= world-repro:1.5
GPU ?= 0
PROMPTS ?= 80
BACKEND ?= ort32
ROOT := $(CURDIR)
RUN = docker run --rm $(RUN_FLAGS) --gpus device=$(GPU) --user $$(id -u):$$(id -g) -e HOME=/tmp -e PROMPTS="$(PROMPTS)" -e BACKEND=$(BACKEND) -v "$(ROOT):/work" $(IMAGE) python3 run.py
ifeq ($(NATIVE),1)
RUN = PROMPTS="$(PROMPTS)" BACKEND=$(BACKEND) python3 run.py
endif
.PHONY: image doctor fetch export compile demo verify build benchmark evaluate pipeline study report regression reproduce
image:
ifneq ($(NATIVE),1)
	docker build --network host -t $(IMAGE) .
endif
doctor fetch export compile demo verify build benchmark evaluate pipeline study report regression reproduce: image
	$(RUN) $@ $(ARGS)
