# RLHF pipeline — single entry point per task. Runs on WSL2 (Linux).
# If `make` is missing in Ubuntu:  sudo apt-get install -y make
#
# Stage 0 (scaffold) targets: setup / setup-conda / lock / prefetch / smoke / clean
# Later stages get added as they are built: sft / reward / dpo / grpo / eval

PYTHON ?= python3
VENV   ?= .venv
PY     := $(VENV)/bin/python
PIP    := $(VENV)/bin/pip
CONFIG ?= configs/base.yaml

.PHONY: help setup setup-conda lock prefetch smoke sft reward dpo grpo eval clean

help:
	@echo "targets:"
	@echo "  setup        create venv on system python + install pinned deps + lock"
	@echo "  setup-conda  same, but via conda env 'rlhf-4060' (python 3.11)"
	@echo "  lock         freeze the resolved env -> requirements.lock.txt and print key versions"
	@echo "  prefetch     download model + small streamed dataset slices once (CONFIG=$(CONFIG))"
	@echo "  smoke        load base model in 4-bit, generate, print VRAM headroom"
	@echo "  sft          run Stage 1 (Supervised Fine-Tuning)"
	@echo "  reward       run Stage 2 (Reward Model)"
	@echo "  dpo          run Stage 3 (Direct Preference Optimization)"
	@echo "  grpo         run Stage 3b (Group Relative Policy Optimization)"
	@echo "  eval         run Stage 4 (Evaluation: Win-rate vs SFT)"
	@echo "  clean        remove venv + run artifacts"

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip wheel
	$(PIP) install -r requirements.txt
	$(PIP) install -e .
	$(MAKE) lock

setup-conda:
	conda env create -f environment.yml
	conda run -n rlhf-4060 pip install -e .
	conda run -n rlhf-4060 pip freeze > requirements.lock.txt
	@echo "conda env 'rlhf-4060' ready; lock written to requirements.lock.txt"

lock:
	@echo "freezing resolved environment -> requirements.lock.txt"
	$(PIP) freeze > requirements.lock.txt
	@echo "----- key locked versions -----"
	@$(PY) -c "import torch, transformers, trl, peft, accelerate, datasets, bitsandbytes as bnb; print('python      ', __import__('sys').version.split()[0]); print('torch       ', torch.__version__, '| cuda', torch.version.cuda, '| avail', torch.cuda.is_available()); print('transformers', transformers.__version__); print('trl         ', trl.__version__); print('peft        ', peft.__version__); print('accelerate  ', accelerate.__version__); print('datasets    ', datasets.__version__); print('bitsandbytes', bnb.__version__)"

prefetch:
	$(PY) scripts/prefetch.py --config $(CONFIG)

smoke:
	$(PY) scripts/smoke.py --config $(CONFIG)

sft:
	$(PY) scripts/sft.py --config $(CONFIG) --config configs/sft.yaml

reward:
	$(PY) scripts/reward.py --config $(CONFIG) --config configs/reward.yaml

dpo:
	$(PY) scripts/dpo.py --config $(CONFIG) --config configs/dpo.yaml

grpo:
	$(PY) scripts/grpo.py --config $(CONFIG) --config configs/grpo.yaml

eval:
	$(PY) scripts/eval.py --config $(CONFIG) --config configs/eval.yaml

clean:
	rm -rf $(VENV) outputs/* data_cache wandb *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
