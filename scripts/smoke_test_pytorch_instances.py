"""Validate two simultaneously live PyTorch models with identical thread policy."""
import argparse
import json
from pathlib import Path
from contextlib import ExitStack

from edge_ai.backend_adapters import create_backend_from_config
from edge_ai.config import BackendConfig
from edge_ai.benchmarking import compare_raw
from edge_ai.exceptions import RuntimeConfigurationError
from edge_ai.preprocessing import load_image_tensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', required=True, choices=('pytorch_cpu','pytorch_cuda'))
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--image', type=Path, default=Path('test_data/ai_generated_car.jpg'))
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    x = load_image_tensor(args.image)
    cfg = BackendConfig(args.backend,args.model,args.threads)
    with ExitStack() as stack:
        a = stack.enter_context(create_backend_from_config(cfg))
        first = a.predict(x)
        b = stack.enter_context(create_backend_from_config(cfg))
        second = b.predict(x)
        third = a.predict(x)
        parity = compare_raw(first,second)['passed'] and compare_raw(first,third)['passed']
        if not parity: raise RuntimeError('Cross-instance parity failed')
        try:
            with create_backend_from_config(BackendConfig(args.backend,args.model,args.threads+1)):
                raise AssertionError('Conflicting thread policy accepted')
        except RuntimeConfigurationError:
            pass
        import torch
        info = dict(intra_op_threads=torch.get_num_threads(), inter_op_threads=torch.get_num_interop_threads())
    print(json.dumps(dict(status='passed',backend=args.backend,live_instances=2,
                          cross_instance_parity=True,conflicting_policy_rejected=True,**info),indent=2))


if __name__ == '__main__':
    main()
