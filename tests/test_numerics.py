import numpy as np
import pytest
import torch
import phoracle
from phoracle.loss import grouped_log10_loss
from phoracle.models.baselines import GenericAdjacencyBaseline
from phoracle.physics.tomography import hartnett_spdc_bridge_qst_objective
from phoracle.optimization.multipair import multipair_2111_qst_objective


@pytest.mark.parametrize('kind', ['query_spatial_cnn_v2', 'amplitude_block_transformer_v2',
    'flat_resmlp_v1', 'query_only', 'additive_circuit_query'])
def test_baseline_backward(kind):
    torch.manual_seed(0)
    model = GenericAdjacencyBaseline({'kind': kind}).eval()
    a = torch.randn(1, 72, 72, 2) * .01
    n = torch.tensor([[[1,0,0,0,1,0,0,0,0]]])
    output = model(a, n)
    assert output.shape == (1, 1)
    assert torch.isfinite(output).all()
    output.sum().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)


def test_loss_mask_and_backward():
    pred = torch.tensor([[-4., -5., -8.]], requires_grad=True)
    target = torch.tensor([[-4.1, -4.8, float('nan')]])
    mask = torch.tensor([[True, True, False]])
    result = grouped_log10_loss(pred, target, mask, photon_totals=torch.tensor([[2,2,4]]))
    expected = ((pred[0,:2] - target[0,:2]) ** 2).mean()
    torch.testing.assert_close(result.absolute, expected)
    result.loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert pred.grad[0,2] == 0


@pytest.mark.parametrize('factory,total', [(hartnett_spdc_bridge_qst_objective,8), (multipair_2111_qst_objective,10)])
def test_qst_reconstruction_and_gradient(factory, total):
    from phoracle.data.circuits import haar_unitary
    class Oracle(torch.nn.Module):
        def forward(self, unitary, patterns):
            assert (patterns.sum(-1) == total).all()
            weights = torch.arange(1,10,dtype=unitary.real.dtype)
            return -4. + .01*(patterns*weights).sum(-1)*unitary[0,0].real
    objective = factory(Oracle(), gradient_checkpointing=False)
    u = torch.tensor(haar_unitary(5,0), requires_grad=True)
    result = objective.evaluate(u)
    assert result.joint_probabilities.shape == (32,10)
    assert result.density_matrix.shape == (16,16)
    torch.testing.assert_close(result.density_matrix, result.density_matrix.mH)
    torch.testing.assert_close(torch.trace(result.density_matrix).real, torch.tensor(1.,dtype=torch.float64))
    result.bures_angle.backward()
    assert torch.isfinite(u.grad).all()


def test_source_to_detector_pipeline():
    from phoracle._physics.core import pulse, structure, mode, grid, library
    from phoracle.physics.source_propagation import TwoModeSPDC
    from phoracle.data.circuits import unreduced_source_state, build_nine_rail_state, haar_unitary, pad_adjacency_9rail
    from phoracle.data.queries import build_fixed_rail_local_reduction
    from phoracle.physics.pnr import compile_query_plan, evaluate_query_plan
    pump = pulse.Pulse.gaussian(energy=1e-12, sigma=1e12, N_sample=21)
    guide = structure.Simple_Waveguide(structure.Waveguide(1e-5))
    modes = mode.ModeSet_PSI(mode.Mode('pump',775,2.,2.), mode.Mode('signal',1550,2.,2.),
        mode.Mode('idler',1550,2.,2.), 'SPDC', 100.)
    omega = modes.signalmode.center_omega + np.arange(-2,3)*1e11
    solver = TwoModeSPDC(pump, guide, modes, grid.FrequencyGrid_TwoMode(omega,omega), use_tqdm=False)
    solver.generate_cell(type='manual', N_cell=2, L_cell=0)
    solver.run()
    covariance = solver.get_covariance_matrix()
    assert covariance.shape == (20,20)
    assert np.isfinite(covariance).all()
    np.testing.assert_allclose(covariance,covariance.conj().T,atol=1e-12)
    source = unreduced_source_state(covariance,omega,omega,{'source':{'frequency_bins_per_arm':5}})
    state = build_nine_rail_state(source,haar_unitary(5,1))
    reduced, _, sizes = build_fixed_rail_local_reduction(state['covariance'],state['number_of_modes'],state['frequency_grid'])
    assert sizes == [4]*9
    a = library.compute_A_from_cov(reduced)
    assert pad_adjacency_9rail(a,sizes,4).shape == (72,72)
    plan = compile_query_plan(sizes,np.array([[1,0,0,0,1,0,0,0,0]]))
    value = evaluate_query_plan(a,plan,device='cpu',dtype=torch.complex128,keep_on_device=False).values
    assert torch.isfinite(value).all()
    assert 0 < value.real.item() < 1
