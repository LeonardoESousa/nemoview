from io import BytesIO
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from nemoview.dashboard_core import (Workspace, example_uploads, group_uploads,
    validate_upload, kinetics, relaxation_targets, relaxation_yields, emission_visibility, visible_rates)
from nemoview.energy_landscape import render_energy_landscape


def test_partial_network_uses_known_decay_and_retains_unknown_population():
    rates=pd.DataFrame({'Transition':['S2->S0','S2~>S1','S2~>T1'], 'Rate':[30.,20.,50.]})
    assert relaxation_targets(rates)=={}
    corrected=relaxation_yields(rates,'S2')
    pop=kinetics(rates,'S2')
    assert corrected.Prob.iloc[0]==pytest.approx(30)
    assert pop.S0.iloc[-1]==pytest.approx(30,abs=2e-4)
    assert pop.S1.iloc[-1]==pytest.approx(20,abs=2e-4)
    assert pop.T1.iloc[-1]==pytest.approx(50,abs=2e-4)
    assert np.allclose(pop[['S0','S1','S2','T1']].sum(axis=1),100)
    assert set(pop.attrs['unresolved_yields_percent'])=={'S1','T1'}


def test_relaxation_never_goes_upward_or_changes_spin():
    rates=pd.DataFrame({'Transition':['S2->S0','S2~>S3','S2~>S1','S2~>T3'], 'Rate':[30.,20.,30.,20.]})
    assert relaxation_targets(rates)=={'S3':'S2'}


def test_actual_molecule_with_s2_ensemble_only():
    uploads,_=example_uploads()
    data=pd.read_csv(BytesIO(uploads[1].content))
    data['ensemble']='S2'
    upload=validate_upload('Ensemble_S2_.lx',data.to_csv(index=False).encode())
    ws=Workspace(group_uploads([upload],['S2 only']))
    rates=ws.calculate('S2 only','rates','S2',2.38,1.4)
    assert not rates.empty
    assert rates.Transition.str.startswith('S2').all()
    assert 'S2->S0' in set(rates.Transition)
    pop=kinetics(rates,'S2')
    assert np.isfinite(pop.to_numpy()).all()
    assert pop.S2.iloc[-1] < 2e-4
    ws.calculate('S2 only','emission','S2',2.38,1.4)


def test_infrared_and_uv_tails_are_not_normalized_to_visible_vials():
    x=np.linspace(200,1400,2401)
    for peak,band in [(950,'Infrared'),(300,'Ultraviolet'),(630,'Visible')]:
        result=emission_visibility(x,np.exp(-.5*((x-peak)/40)**2))
        assert result['band']==band
        assert 0 <= result['visible_fraction'] <= 1
        assert (result['color'] is not None)==(band=='Visible')
    assert emission_visibility(x,np.zeros_like(x))['color'] is None


def test_overlapping_energy_labels_coalesce_without_changing_rates():
    rates=pd.DataFrame({'Transition':['S1->S0','S1~>T1','T1->S0','T1~>S1'],
        'Rate':[1.,1.,1.,1.], 'Error':[0.]*4,'Prob':[50.]*4,
        'AvgDE+L':[1.77,.02,1.68,.094]})
    original=rates.copy(deep=True)
    def inspect(fig,*args,**kwargs):
        labels=[text.get_text() for text in fig.axes[0].texts]
        assert labels.count('1.77')==1
        assert '1.68' in labels and '1.79' in labels
    with patch.object(Figure,'savefig',inspect):
        render_energy_landscape(rates)
    pd.testing.assert_frame_equal(original,rates)


def test_table_cutoff_keeps_exact_threshold_and_excludes_zero_rates():
    rates=pd.DataFrame({'Rate':[1.,2.,0.,3.], 'Prob':[4.99,5.,100.,99.]})
    assert list(visible_rates(rates,5).index)==[1,3]


def test_resize_changes_canvas_dimensions():
    rates=pd.DataFrame({'Transition':['S1->S0'],'Rate':[1.],'Error':[0.],
                        'Prob':[100.],'AvgDE+L':[2.]})
    import struct
    image=render_energy_landscape(rates,figsize=(6.,3.))
    assert struct.unpack('>II',image[16:24])==(3200,1600)
