import argparse
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'third_party/diffusion-policy'))

from internnav.evaluator import Evaluator  # noqa: E402
import yawrec.evaluator  # noqa: E402,F401  注册 habitat_vln_yawlog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("eval_config_module", args.config)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_config_module"] = mod
    spec.loader.exec_module(mod)
    Evaluator.init(mod.eval_cfg).eval()


if __name__ == '__main__':
    main()