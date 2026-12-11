import pytest
import torch
from torch.distributions import Categorical
from racer_rmappo.region_benchmark import select_network_action


def test_greedy_default_unchanged_and_masks_respected():
    d=Categorical(probs=torch.tensor([[.7,0.,.1,.2]]))
    action,meta=select_network_action(d)
    assert action==0 and meta['reason']=='GREEDY_NETWORK'
    assert meta['wait_probability']==pytest.approx(.2)
    assert meta['pose_probability_mass']==pytest.approx(.7)


def test_sample_stream_replays_without_global_rng_changes():
    d=Categorical(probs=torch.tensor([[.7,0.,.1,.2]]));g=torch.Generator().manual_seed(7)
    before=torch.get_rng_state().clone()
    a=[select_network_action(d,'categorical',g)[0] for _ in range(500)]
    assert torch.equal(before,torch.get_rng_state())
    torch.manual_seed(12345);g=torch.Generator().manual_seed(7)
    b=[select_network_action(d,'categorical',g)[0] for _ in range(500)]
    assert a==b and 1 not in a and 0<a.count(3)<200 and len(set(a))==3
    assert select_network_action(d,'categorical',g)[1]['reason']=='SAMPLED_NETWORK'


def test_forced_action_is_valid_and_missing_rng_rejected():
    d=Categorical(probs=torch.tensor([[0.,0.,0.,1.]]));g=torch.Generator().manual_seed(9)
    assert all(select_network_action(d,'categorical',g)[0]==3 for _ in range(8))
    with pytest.raises(ValueError):select_network_action(d,'categorical')
    with pytest.raises(ValueError):select_network_action(d,'temperature')
