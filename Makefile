IMAGE ?= world-repro:1.5
GPU ?= 0
PROMPTS ?= 80
BACKEND ?= ort32
ROOT := $(CURDIR)
RUN = docker run --rm $(RUN_FLAGS) --gpus device=$(GPU) --user $$(id -u):$$(id -g) -e HOME=/tmp -e PROMPTS="$(PROMPTS)" -e BACKEND=$(BACKEND) -v "$(ROOT):/work" $(IMAGE)
ifeq ($(NATIVE),1)
RUN = PROMPTS="$(PROMPTS)" BACKEND=$(BACKEND) python3 run.py
endif
.PHONY: image doctor fetch export compile demo verify batch-check build benchmark evaluate pipeline study report regression reproduce rows open-demo open-freeze open-check open-bench open-ort open-deploy open-profiles open-sensitivity open-pair open-padding open-eval
image:
ifneq ($(NATIVE),1)
	docker build -t $(IMAGE) .
endif
doctor fetch export compile demo verify batch-check build benchmark evaluate pipeline study report regression reproduce rows open-demo open-freeze open-check open-bench open-ort open-deploy open-profiles open-sensitivity open-pair open-padding open-eval: image
	$(RUN) $@ $(ARGS)
