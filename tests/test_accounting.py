import numpy as np
import pytest
from src.data import Carbon,Outcome,profile_cost,cumulative_profile
from src.data import derive_profile


def test_cached_integrals_match_independent_integration():
    rng=np.random.default_rng(27)
    c=Carbon(np.arange(0,86400,900),rng.uniform(100,400,96))
    edges=np.r_[0,np.arange(17,4000,20),4000]
    o=Outcome(4000,edges,rng.uniform(100,5000,len(edges)-1),'trace_provisional',0,4000,'COMPLETED')
    xx,ee,cc=cumulative_profile(o,c,101)
    for _ in range(100):
        lo,hi=np.sort(rng.uniform(0,4000,2))
        energy,kg=profile_cost(o,c,101,lo,hi)
        cached=(np.interp(hi,xx,ee)-np.interp(lo,xx,ee),np.interp(hi,xx,cc)-np.interp(lo,xx,cc))
        assert cached==pytest.approx((energy,kg),rel=1e-10,abs=1e-10)


def test_power_arrays_are_not_stretched_or_zero_filled():
    assert derive_profile([],0,60) is None
    assert derive_profile([1000],0,600) is None
    assert derive_profile([1000,None,1000,1000],0,60) is None
    edges,values=derive_profile([1000,2000,3000],2,58)
    assert np.array_equal(edges,[0,38,58])
    assert np.array_equal(values,[1000,2000])


def test_causal_forecast_sources_precede_decision():
    c=Carbon(np.arange(0,3*86400,900),np.arange(288,dtype=float))
    forecast=c.forecast(86400)
    assert np.array_equal(forecast,np.arange(96))
    c.values[96:]=9999
    assert np.array_equal(forecast,c.forecast(86400))


@pytest.mark.parametrize('step',[300,900,1800])
def test_carbon_resolution_and_boundary_integrals(step):
    c=Carbon(np.arange(0,86400,step),np.full(86400//step,200.))
    assert c.step == step and c.end == 86400
    assert c.integral(1,86399) == pytest.approx(200*86398)
    o=Outcome(4000,np.array([0.,17.,4000.]),np.array([1000.,2000.]),'estimated',0,4000,'COMPLETED')
    edges,ee,cc=cumulative_profile(o,c,101)
    assert (ee[-1],cc[-1]) == pytest.approx(profile_cost(o,c,101))


def test_carbon_rejects_gaps_duplicates_and_nonfinite():
    for times,values in [([0,300,900],[1,2,3]),([0,300,300],[1,2,3]),([0,300],[1,np.nan])]:
        with pytest.raises(ValueError):Carbon(times,values)
