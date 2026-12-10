"""Compare identical adapted G1 weights and recorded observations across two JAX runtimes."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import unflatten_dict

parser = argparse.ArgumentParser()
parser.add_argument('device', choices=['cpu', 'gpu'])
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
root = args.root.resolve()
assert jax.devices()[0].platform == args.device
# Octo 1.5 uses two historical public JAX names.
if not hasattr(jax.random, 'KeyArray'):
    jax.random.KeyArray = jax.Array
if not hasattr(jax, 'tree_map'):
    jax.tree_map = jax.tree_util.tree_map
jax.config.update('jax_threefry_partitionable', False)
jax.config.update('jax_default_matmul_precision', 'highest')

from octo.model.octo_module import OctoModule


def load_tree(name):
    with np.load(root / name) as data:
        return unflatten_dict({tuple(path.split('/')): jnp.asarray(data[path]) for path in data})


model = OctoModule.create(**json.loads((root / 'g1_model_config.json').read_text())['model'])
params = load_tree('g1_init_params.npz')
batch = load_tree('g1_reference_batch.npz')
obs, task, actions = batch['observation'], batch['task'], batch['action']
mask = obs['timestep_pad_mask']
key = jax.random.PRNGKey(42)


def encode(parameters):
    bound = model.bind({'params': parameters})
    return bound.octo_transformer(obs, task, mask, train=False)


encoded = jax.jit(encode)(params)
tokens = np.asarray(encoded['readout_action'].tokens)
assert np.isfinite(tokens).all()


def head_loss(head):
    bound = model.bind({'params': {'heads_action': head}}, rngs={'dropout': key})
    loss, _ = bound.heads['action'].loss(encoded, actions, mask, jnp.ones(actions.shape, bool), train=False)
    return loss


head = params['heads_action']
loss, grad = jax.jit(jax.value_and_grad(head_loss))(head)
norm = float(jnp.sqrt(sum(jnp.vdot(g, g) for g in jax.tree_util.tree_leaves(grad))))
assert np.isfinite(float(loss)) and np.isfinite(norm) and norm > 0
# Use the same diffusion noise for both evaluations of this numerical gradient check.
rate = 1e-4 / max(1., norm)
updated = jax.tree_util.tree_map(lambda w, g: w-rate*g, head, grad)
after = float(jax.jit(head_loss)(updated))
assert after < float(loss), (after, float(loss), norm)
receipt = dict(device=str(jax.devices()[0]), jax=jax.__version__, loss=float(loss),
               loss_after_gradient_step=after, gradient_norm=norm, token_shape=list(tokens.shape))
ref = root / 'g1_readout_cpu.npy'
if args.device == 'cpu':
    np.save(ref,tokens)
else:
    expected = np.load(ref)
    cpu = json.loads((root/'g1_accelerator_cpu.json').read_text())
    np.testing.assert_allclose(tokens, expected, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(float(loss), cpu['loss'], atol=2e-3, rtol=1e-3)
    receipt['max_token_error'] = float(np.abs(tokens-expected).max())
(root/f'g1_accelerator_{args.device}.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt), flush=True)
