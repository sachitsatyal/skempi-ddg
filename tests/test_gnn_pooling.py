"""Pooling of mutated residues in the interface GNN.

The first GNN run did not train at all: validation RMSE never improved past
epoch 0 and R^2 came out at -0.004. Two causes, both covered here and in the
model's input normalisation:

  1. mut_pool used global_mean_pool(x * is_mut), dividing the mutated-node sum
     by the graph's TOTAL node count. One substitution in a 100-node interface
     arrived attenuated 100x, and the attenuation varied with interface size.
  2. graphs with no mutated node inside the shell (~30% of records) produced an
     all-zero block indistinguishable from a genuinely zero-valued mutation.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.models.gnn import masked_mean_pool


def test_averages_over_masked_nodes_only():
    x = torch.tensor([[1.0], [3.0], [100.0], [200.0]])
    mask = torch.tensor([[1.0], [1.0], [0.0], [0.0]])
    batch = torch.tensor([0, 0, 0, 0])
    pooled, has_any = masked_mean_pool(x, mask, batch, 1)
    assert torch.allclose(pooled, torch.tensor([[2.0]]))      # mean(1, 3)
    assert torch.allclose(has_any, torch.tensor([[1.0]]))


def test_result_is_independent_of_graph_size():
    """The bug: adding unmutated nodes used to shrink the pooled signal."""
    x_small = torch.tensor([[4.0], [0.0]])
    mask_small = torch.tensor([[1.0], [0.0]])
    small, _ = masked_mean_pool(x_small, mask_small, torch.tensor([0, 0]), 1)

    pad = 98
    x_big = torch.cat([torch.tensor([[4.0]]), torch.zeros(pad, 1)])
    mask_big = torch.cat([torch.tensor([[1.0]]), torch.zeros(pad, 1)])
    big, _ = masked_mean_pool(x_big, mask_big, torch.zeros(pad + 1, dtype=torch.long), 1)

    assert torch.allclose(small, big)
    assert torch.allclose(big, torch.tensor([[4.0]]))
    # What the old implementation would have produced instead:
    assert not torch.allclose(big, torch.tensor([[4.0 / (pad + 1)]]))


def test_graph_with_no_masked_node_is_zero_and_flagged():
    x = torch.tensor([[5.0], [7.0]])
    mask = torch.zeros(2, 1)
    pooled, has_any = masked_mean_pool(x, mask, torch.tensor([0, 0]), 1)
    assert torch.allclose(pooled, torch.zeros(1, 1))
    assert torch.allclose(has_any, torch.zeros(1, 1))


def test_batches_are_pooled_independently():
    #        g0: nodes 0,1 (node 0 masked) | g1: nodes 2,3 (both masked) | g2: none
    x = torch.tensor([[2.0], [99.0], [4.0], [6.0], [50.0]])
    mask = torch.tensor([[1.0], [0.0], [1.0], [1.0], [0.0]])
    batch = torch.tensor([0, 0, 1, 1, 2])
    pooled, has_any = masked_mean_pool(x, mask, batch, 3)
    assert torch.allclose(pooled, torch.tensor([[2.0], [5.0], [0.0]]))
    assert torch.allclose(has_any, torch.tensor([[1.0], [1.0], [0.0]]))


def test_multidimensional_features():
    x = torch.tensor([[1.0, 10.0], [3.0, 30.0], [0.0, 0.0]])
    mask = torch.tensor([[1.0], [1.0], [0.0]])
    pooled, _ = masked_mean_pool(x, mask, torch.tensor([0, 0, 0]), 1)
    assert torch.allclose(pooled, torch.tensor([[2.0, 20.0]]))


def test_two_masked_nodes_average_rather_than_sum():
    """A double mutant must not read as twice the signal of a single one."""
    x = torch.tensor([[4.0], [4.0]])
    mask = torch.ones(2, 1)
    pooled, _ = masked_mean_pool(x, mask, torch.tensor([0, 0]), 1)
    assert torch.allclose(pooled, torch.tensor([[4.0]]))


# --- node feature layout -------------------------------------------------

def test_struct_and_embedding_blocks_are_split_at_42():
    """Node features are [wt(20) | mut(20) | is_mut(1) | side(1) | esm(...)].
    The model squeezes only the embedding tail, so the split point matters:
    off by one and the is-mutated flag gets dropped into the dropout path."""
    from src.models.gnn import InterfaceGNN

    model = InterfaceGNN(in_dim=42 + 1280, hidden=16, n_layers=1,
                         embed_proj_dim=8, global_dim=0)
    assert model.struct_dim == 42
    assert model.embed_proj is not None
    # LayerNorm over the embedding tail only.
    assert model.embed_proj[0].normalized_shape == (1280,)
    # Projection input = 42 structural dims passed through + 8 squeezed.
    assert model.node_proj.in_features == 50


def test_no_squeeze_when_embed_proj_dim_is_unset():
    from src.models.gnn import InterfaceGNN

    model = InterfaceGNN(in_dim=42 + 1280, hidden=16, n_layers=1,
                         embed_proj_dim=None, global_dim=0)
    assert model.embed_proj is None
    assert model.node_proj.in_features == 42 + 1280


def test_structure_only_input_has_no_embedding_tail():
    """use_node_embeddings: false gives 42-dim nodes and nothing to squeeze."""
    from src.models.gnn import InterfaceGNN

    model = InterfaceGNN(in_dim=42, hidden=16, n_layers=1,
                         embed_proj_dim=64, global_dim=0)
    assert model.embed_proj is None
    assert model.node_proj.in_features == 42


def test_global_delta_widens_the_readout():
    from src.models.gnn import InterfaceGNN

    without = InterfaceGNN(in_dim=42, hidden=32, n_layers=1, global_dim=0)
    with_delta = InterfaceGNN(in_dim=42, hidden=32, n_layers=1,
                              global_dim=1280, global_proj_dim=64)
    assert without.head[0].in_features == 32 * 3 + 1
    assert with_delta.head[0].in_features == 32 * 3 + 1 + 64
    assert with_delta.global_proj is not None


def test_regularised_config_is_far_smaller_than_the_first_attempt():
    """The first GNN had ~1M parameters for 4.1k training graphs."""
    from src.models.gnn import InterfaceGNN

    original = InterfaceGNN(in_dim=42 + 1280, hidden=256, n_layers=3,
                            embed_proj_dim=None, global_dim=0)
    regularised = InterfaceGNN(in_dim=42 + 1280, hidden=128, n_layers=2,
                               embed_proj_dim=64, global_dim=1280,
                               global_proj_dim=128)
    n_original = sum(p.numel() for p in original.parameters())
    n_reg = sum(p.numel() for p in regularised.parameters())
    assert n_original > 900_000
    assert n_reg < n_original / 2


def test_zero_layers_means_no_message_passing():
    """The gnn_nomp control: same features and pooling, no graph propagation.
    Must construct and run rather than erroring on an empty conv stack."""
    from src.models.gnn import InterfaceGNN

    model = InterfaceGNN(in_dim=42, hidden=16, n_layers=0, global_dim=0)
    assert len(model.convs) == 0
    assert len(model.norms) == 0

    class FakeData:
        pass

    data = FakeData()
    data.x = torch.zeros(6, 42)
    data.x[0, 40] = 1.0                      # one mutated node in graph 0
    data.edge_index = torch.zeros((2, 0), dtype=torch.long)
    data.edge_attr = torch.zeros((0, 1))
    data.batch = torch.tensor([0, 0, 0, 1, 1, 1])

    model.eval()
    with torch.no_grad():
        out = model(data)
    assert out.shape == (2,)
    assert torch.isfinite(out).all()


def test_zero_layer_model_is_much_smaller():
    from src.models.gnn import InterfaceGNN

    with_mp = InterfaceGNN(in_dim=42, hidden=128, n_layers=2, global_dim=0)
    without = InterfaceGNN(in_dim=42, hidden=128, n_layers=0, global_dim=0)
    n_with = sum(p.numel() for p in with_mp.parameters())
    n_without = sum(p.numel() for p in without.parameters())
    assert n_without < n_with
