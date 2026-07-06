import importlib
import sys

import datasets
import torch
import transformers
import accelerate
import peft
import trl


def main() -> int:
    print("python", sys.version)
    print("torch", torch.__version__)
    print("cuda_available", torch.cuda.is_available())
    print("torch_cuda", torch.version.cuda)
    print("transformers", transformers.__version__)
    print("accelerate", accelerate.__version__)
    print("peft", peft.__version__)
    print("trl", trl.__version__)
    print("datasets", datasets.__version__)

    for module_name in [
        "src.verified_senators",
        "src.rag",
    ]:
        importlib.import_module(module_name)
        print("import_ok", module_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
